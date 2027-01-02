/// @file conv3d.cu
/// @brief CUDA Conv3D — the 3-D implicit GEMM of conv3d_common.cuh, posed as a
///        forward gather.
///
/// The activation is NDHWC and the weight DHWIO [KD][KH][KW][IC/G][OC], so the
/// reduction's k index (tap·IC/G + ic) is the weight's own innermost order and
/// its OC axis is contiguous. Both are walked through their strides anyway, so
/// a padded weight reads correctly.
///
/// The quantized family has its own int8 tile here (raw s8 DHWIO weight only),
/// and its prepacked blob is refused — that is the CPU im2col route's. The
/// float route takes f32, f16 and bf16; any dtype without an instantiation is
/// unsupported.

#include "conv3d_common.cuh"
#include "conv_i8_common.cuh"
#include "nnops/core/tensor_layout.hpp"
#include "nnops/ops/conv3d.hpp"
#include "nnops/detail/padding.hpp"

#include <climits>
#include <span>
#include "../common/device.hpp"

namespace nnops::backend::cuda {

Status conv3d_i8_cuda(const Conv3DAttributes& attrs, TensorView& output,
                      std::span<const TensorView> inputs, const ComputeContext& ctx);
namespace {

using namespace conv3d;

template <class Elem>
Status conv3d_impl(const C3Params& p, dim3 grid, int tile, cudaStream_t stream)
{
    return c3_launch<Elem, false>(p, grid, tile, stream);
}

} // anonymous namespace


namespace {

// ============================================================
// Quantized Conv3D — the shared int8 implicit-GEMM tile
// ============================================================

struct C3I8Geom {
    int N, ID, IH, IW, IC, OD, OH, OW, OC, G, icg, ocg;
    int KD, KH, KW, SD, SH, SW, DD, DH, DW, PD, PH, PW;
    int64_t in_batch, in_d, in_h, in_w, in_c;
    int64_t out_batch, out_d, out_h, out_w, out_c;
    int64_t w_kd, w_kh, w_kw, w_ic, w_oc;
    int M, K, k_tiles, w_nblk;
    const int8_t* w_panel;
    const void* input;
    void* output;
    const void* bias;
    ConvParams epi;
    ConvI8Aux aux;
};

struct C3I8PackGeom {
    const int8_t* W;
    int8_t* panels;
    int32_t* rb;
    int G, icg, ocg, oc, K, kt, nblk;
    int KD, KH, KW;
    int64_t w_kd, w_kh, w_kw, w_ic, w_oc;
};

__global__ void conv3d_i8_pack_kernel(const C3I8PackGeom q) {
    constexpr int BN = 64, BK = 64, LD = 80, KV = 16, VC = BK / KV;
    const int64_t panel = int64_t(BN) * LD;
    const int khkw = q.KH * q.KW;
    const int64_t chunks = int64_t(q.G) * q.kt * q.nblk * BN * VC;
    int8_t* const panels = q.panels;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < chunks;
         i += int64_t(gridDim.x) * blockDim.x) {
        int64_t r = i;
        const int c = int(r % VC);
        r /= VC;
        const int row = int(r % BN);
        r /= BN;
        const int nb = int(r % q.nblk);
        r /= q.nblk;
        const int kti = int(r % q.kt);
        const int g = int(r / q.kt);
        const int n = nb * BN + row;
        int8_t* const dst = panels + ((int64_t(g) * q.kt + kti) * q.nblk + nb) * panel +
                            row * LD + c * KV;
        if (n >= q.ocg) {
            *reinterpret_cast<uint4*>(dst) = uint4{};
            continue;
        }
        const int8_t* const row_w =
            q.W + int64_t(g) * q.ocg * q.w_oc + int64_t(n) * q.w_oc;
        int k = kti * BK + c * KV;
        int tap = k / q.icg;
        int ic = k - tap * q.icg;
        int kd = tap / khkw;
        int rem = tap - kd * khkw;
        int kh = rem / q.KW;
        int kw = rem - kh * q.KW;
        int64_t off = int64_t(kd) * q.w_kd + int64_t(kh) * q.w_kh +
                      int64_t(kw) * q.w_kw + int64_t(ic) * q.w_ic;
        uint8_t bytes[KV];
#pragma unroll
        for (int j = 0; j < KV; ++j) {
            bytes[j] = static_cast<uint8_t>((k < q.K) ? row_w[off] : int8_t(0));
            ++k;
            off += q.w_ic;
            if (++ic == q.icg) {
                ic = 0;
                off -= int64_t(q.icg) * q.w_ic;
                ++kw;
                off += q.w_kw;
                if (kw == q.KW) {
                    kw = 0;
                    off -= int64_t(q.KW) * q.w_kw;
                    ++kh;
                    off += q.w_kh;
                    if (kh == q.KH) {
                        kh = 0;
                        off -= int64_t(q.KH) * q.w_kh;
                        ++kd;
                        off += q.w_kd;
                    }
                }
            }
        }
        uint4 v;
        uint8_t* vb = reinterpret_cast<uint8_t*>(&v);
        int32_t sum = 0;
#pragma unroll
        for (int j = 0; j < KV; ++j) {
            vb[j] = bytes[j];
            sum += int32_t(int8_t(bytes[j]));
        }
        *reinterpret_cast<uint4*>(dst) = v;
        atomicAdd(&q.rb[g * q.ocg + n], sum);
    }
}

template <int V> struct C3VecOps;
template <> struct C3VecOps<16> {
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
template <> struct C3VecOps<8> {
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
template <> struct C3VecOps<4> {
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
template <> struct C3VecOps<1> {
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

template <class S, class AElem, int KVec>
__global__ __launch_bounds__(S::threads, S::MinBlocks)
void conv3d_gemm_i8_kernel(const C3I8Geom g) {
    constexpr int BM = S::BM;
    constexpr int BN = S::BN;
    constexpr int BK = S::BK;
    constexpr int ST = S::stages;
    constexpr int LD = S::LD;
    using VO = C3VecOps<KVec>;
    using V = typename VO::T;
    constexpr bool kU8 = std::is_same_v<AElem, uint8_t>;
    constexpr int vecs_per_row = BK / KVec;
    constexpr int passes = (BM * vecs_per_row) / S::threads;
    static_assert(passes >= 1 && (BM * vecs_per_row) % S::threads == 0, "bad A fill");

    extern __shared__ __align__(16) unsigned char smem[];
    int8_t* const sAbase = reinterpret_cast<int8_t*>(smem);
    int8_t* const sBbase = sAbase + ST * S::kABytes;
    __shared__ int32_t s_ra[BM];
    const int tid = int(threadIdx.x);
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int warp_m = warp / S::wn;
    const int warp_n = warp - warp_m * S::wn;
    const int M = g.M;
    const int N = g.ocg;
    const int K = g.K;
    const int m0 = int(blockIdx.x) * BM;
    const int n0 = int(blockIdx.y) * BN;
    const int zb = int(blockIdx.z) / g.G;
    const int grp = int(blockIdx.z) - zb * g.G;
    const int gi = grp * g.ocg;
    if (tid < BM) {
        s_ra[tid] = 0;
    }
    __syncthreads();

    const AElem* const in =
        static_cast<const AElem*>(g.input) + zb * g.in_batch + int64_t(grp) * g.icg * g.in_c;
    const int k_tiles = g.k_tiles;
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

        // B: one 16 B chunk per thread, straight out of the packed panel.
        {
            constexpr int chunks_per_row = BK / 16;
            const int row = tid / chunks_per_row;
            const int cc = (tid % chunks_per_row) * 16;
            const int8_t* const panel =
                g.w_panel + ((int64_t(grp) * k_tiles + kt) * g.w_nblk + int(blockIdx.y)) *
                                (int64_t(BN) * LD);
            cp_async_ca_16B(sB + row * LD + cc, panel + row * LD + cc);
        }

        // A: one vector per (row, k-vector) slot.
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
            const int od = pixel / (g.OH * g.OW);
            const int rem_p = pixel - od * g.OH * g.OW;
            const int oh = rem_p / g.OW;
            const int ow = rem_p - oh * g.OW;
            const int tap = k / g.icg;
            const int ic = k - tap * g.icg;
            const int khkw = g.KH * g.KW;
            const int kd = tap / khkw;
            const int rem = tap - kd * khkw;
            const int kh = rem / g.KW;
            const int kw = rem - kh * g.KW;
            const int id = od * g.SD - g.PD + kd * g.DD;
            const int ih = oh * g.SH - g.PH + kh * g.DH;
            const int iw = ow * g.SW - g.PW + kw * g.DW;
            const bool valid = unsigned(id) < unsigned(g.ID) &&
                               unsigned(ih) < unsigned(g.IH) &&
                               unsigned(iw) < unsigned(g.IW);
            if (valid) {
                const int64_t off = int64_t(id) * g.in_d + int64_t(ih) * g.in_h +
                                    int64_t(iw) * g.in_w + int64_t(ic) * g.in_c;
                const V v = VO::load(in + off);
                VO::store(sA + row * LD + col0, v);
                ra_acc[ps] += VO::sum(v, kU8);
            } else {
                const uint8_t rep = static_cast<uint8_t>(static_cast<AElem>(g.aux.zp_x));
                VO::store(sA + row * LD + col0, VO::splat(rep));
                ra_acc[ps] += g.aux.zp_x * KVec;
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

    const ConvParams& ep = g.epi;
    const ConvI8Aux& ax = g.aux;
    const int64_t esz = ax.out_kind == 0 ? 4 : (ax.out_kind == 1 ? 2 : 1);
    const int cm = lane / 4;
    const int cn = 2 * (lane % 4);
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
        const int gm = m0 + warp_m * S::WM + i * 16 + cm;
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int m = gm + rr * 8;
            if (m >= M) {
                continue;
            }
            const int od = m / (g.OH * g.OW);
            const int rem = m - od * g.OH * g.OW;
            const int oh = rem / g.OW;
            const int ow = rem - oh * g.OW;
            const int64_t pix_base = zb * g.out_batch + int64_t(od) * g.out_d +
                                     int64_t(oh) * g.out_h + int64_t(ow) * g.out_w;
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
                    const float sw = conv_i8_w_scale(ax, oc);
                    const int32_t zw = conv_i8_w_zp(ax, oc);
                    const int32_t rb = ax.r_b[oc];
                    const int32_t v = acc[i][j][rr * 2 + cc] - ax.zp_x * rb -
                                      (ra_row - K * ax.zp_x) * zw;
                    const int64_t obase = pix_base + oc * g.out_c;
                    auto store = [&](auto val) {
                        using T = decltype(val);
                        char* const dp = static_cast<char*>(g.output) + obase * esz;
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
                    conv_i8_finish(ep, ax, v, sw, g.bias, oc, g.bias != nullptr, store);
                }
            }
        }
    }
}

template <class S, class AElem, int KVec>
Status launch_conv3d_i8(const C3I8Geom& g, dim3 grid, cudaStream_t stream) {
    const size_t smem = S::kSmemBytes;
    (void)device_set_dyn_smem(
        reinterpret_cast<const void*>(&conv3d_gemm_i8_kernel<S, AElem, KVec>), smem);
    conv3d_gemm_i8_kernel<S, AElem, KVec><<<grid, S::threads, smem, stream>>>(g);
    return cuda_launch_status();
}

} // anonymous namespace

Status conv3d_cuda(const Conv3DAttributes& attrs, TensorView& output,
                   std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const TensorView& act = inputs[0];
    const TensorView& wgt = inputs[1];
    const TensorView* bias = inputs.size() > 2 ? &inputs[2] : nullptr;

    // The quantized family's route lives below; the prepacked blob is the CPU
    // im2col route's — this kernel reads the raw weight's own strides.
    if (is_quantized_conv3d(wgt.data_type())) {
        return conv3d_i8_cuda(attrs, output, inputs, ctx);
    }
    if (is_packed_conv3d_weight(wgt.layout())) {
        return Status::unsupported;
    }
    const DataType dt = act.data_type();
    if ((dt != DataType::f32 && dt != DataType::f16 && dt != DataType::bf16) ||
        wgt.data_type() != dt || output.data_type() != dt || wgt.rank() != 5) {
        return Status::unsupported;
    }
    if (output.numel() == 0) {
        return Status::ok;
    }

    C3Params p;
    c3_fill_geometry(p, attrs, act, wgt, output, bias, static_cast<int>(wgt.shape(3)), 0);

    // DHWIO [KD][KH][KW][IC/G][OC].
    p.w_kd = wgt.stride_elems(0);
    p.w_kh = wgt.stride_elems(1);
    p.w_kw = wgt.stride_elems(2);
    p.w_ic = wgt.stride_elems(3);
    p.w_oc = wgt.stride_elems(4);
    // A group steps along the weight's OC axis, whose stride is one.
    p.w_group = p.ocg * p.w_oc;

    // 16 B copies: a tap's channel run is contiguous and aligned, and so is the
    // weight's output channel run — DHWIO puts OC innermost with stride one.
    const int64_t ch = 16 / int64_t(data_type_size(dt));
    p.fill_vec = p.in_c == 1 && p.icg % ch == 0 && p.in_w % ch == 0 &&
                 p.in_batch % ch == 0 &&
                 reinterpret_cast<uintptr_t>(p.in) % 16 == 0;
    p.w_vec = p.w_oc == 1 && p.ocg % ch == 0 && p.w_ic % ch == 0 && p.w_kd % ch == 0 &&
              reinterpret_cast<uintptr_t>(p.w) % 16 == 0;

    p.pre_act = 0; // Conv3D has one add_to order: the residual after the epilogue

    // The gather's offsets are 32-bit, and the grid's z axis is 16-bit.
    if (!c3_geometry_ok(p, act.shape(0))) {
        return Status::unsupported;
    }

    if (!c3_rows_fit<false>(p)) {
        return Status::unsupported;
    }

    const bool fp32 = dt == DataType::f32;
    const int tile = fp32 ? 0 : c3_pick_tile16(p, int64_t(act.shape(0)), false);
    const int64_t bm = fp32 ? int64_t(c3_bm<float, false>()) : int64_t(c3_bm16(tile));
    const int64_t bn = fp32 ? int64_t(c3_bn<float, false>()) : int64_t(c3_bn16(tile));
    const dim3 grid(static_cast<unsigned>(ceil_div(p.m, bm)),
                    static_cast<unsigned>(ceil_div(int64_t(p.ocg), bn)),
                    static_cast<unsigned>(int64_t(act.shape(0)) * p.groups));
    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    DeviceScratch quant_sc, quant_zp;
    const Status qst = stage_epi_quant(attrs.epilogue, p, stream, quant_sc, quant_zp);
    if (!is_ok(qst)) {
        return qst;
    }

    if (dt == DataType::f32) {
        return conv3d_impl<float>(p, grid, tile, stream);
    }
    C3Params q;
    if (dt == DataType::f16) {
        const detail::GemmWorkspace ws = c3_pack_for_tile<__half>(p, tile, q, stream);
        const Status st =
            conv3d_impl<__half>(ws.ptr != nullptr ? q : p, grid, tile, stream);
        if (ws.ptr != nullptr) {
            detail::gemm_workspace_free(ws, stream);
        }
        return st;
    }
    const detail::GemmWorkspace ws = c3_pack_for_tile<__nv_bfloat16>(p, tile, q, stream);
    const Status st =
        conv3d_impl<__nv_bfloat16>(ws.ptr != nullptr ? q : p, grid, tile, stream);
    if (ws.ptr != nullptr) {
        detail::gemm_workspace_free(ws, stream);
    }
    return st;
}


namespace {

Status conv3d_i8_cuda_impl(const Conv3DAttributes& attrs, TensorView& output,
                           std::span<const TensorView> inputs, const ComputeContext& ctx) {
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const TensorView& act = inputs[0];
    const TensorView& wgt = inputs[1];
    const TensorView* bias = inputs.size() > 2 ? &inputs[2] : nullptr;

    if (wgt.data_type() != DataType::s8 || wgt.rank() != 5) {
        return Status::unsupported;
    }
    if (!is_channel_last_weight_3d(wgt.layout()) || is_packed_conv3d_weight(wgt.layout())) {
        return Status::unsupported;
    }
    const DataType adt = act.data_type();
    const DataType odt = output.data_type();
    if (adt != DataType::u8 && adt != DataType::s8 && adt != DataType::f32 &&
        adt != DataType::f16) {
        return Status::unsupported;
    }
    if (odt != DataType::f32 && odt != DataType::f16 && odt != DataType::s8 &&
        odt != DataType::u8) {
        return Status::unsupported;
    }
    if (attrs.add_to) {
        return Status::unsupported;
    }
    const bool fp_act = adt == DataType::f32 || adt == DataType::f16;
    const bool int_out = odt == DataType::s8 || odt == DataType::u8;
    if (fp_act) {
        if (odt != adt) {
            return Status::unsupported;
        }
        const QuantParams& qa = act.quant_params();
        if (!(qa.is_active() &&
              (qa.granularity == QuantGranularity::PerTensor ||
               qa.granularity == QuantGranularity::PerToken))) {
            return Status::invalid_argument;
        }
        if (attrs.act_quant_dtype != DataType::s8 &&
            attrs.act_quant_dtype != DataType::u8) {
            return Status::unsupported;
        }
    }
    if (bias != nullptr) {
        const DataType bdt = bias->data_type();
        if (int_out ? bdt != DataType::s32 : bdt != odt) {
            return Status::unsupported;
        }
    }
    if (!is_channel_last(act.layout()) || !is_channel_last(output.layout())) {
        return Status::unsupported;
    }
    if (output.numel() == 0) {
        return Status::ok;
    }

    const QuantParams& qa = act.quant_params();
    const float sc_x = qa.scale_data != nullptr ? qa.scale_data[0] : qa.scale;
    const int32_t zp_x = qa.zero_point_data != nullptr ? qa.zero_point_data[0] : qa.zero_point;
    if (fp_act && !(sc_x > 0.0f)) {
        return Status::invalid_argument;
    }
    const DataType plane_dt = fp_act ? attrs.act_quant_dtype : adt;
    const bool a_u8 = plane_dt == DataType::u8;

    const int N = int(act.shape(0));
    const int ID = int(act.shape(1));
    const int IH = int(act.shape(2));
    const int DW_ = int(act.shape(3));
    const int IC = int(act.shape(4));
    const int OD = int(output.shape(1));
    const int OH = int(output.shape(2));
    const int OW = int(output.shape(3));
    const int OC = int(output.shape(4));
    const int G = int(attrs.groups);
    const int icg = IC / G;
    const int ocg = OC / G;
    const int KD = int(attrs.kernel_size[0]);
    const int KH = int(attrs.kernel_size[1]);
    const int KW = int(attrs.kernel_size[2]);
    if (icg <= 0 || ocg <= 0 || KD <= 0 || KH <= 0 || KW <= 0) {
        return Status::unsupported;
    }

    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    DeviceWorkspace act_ws;
    void* a_dev = const_cast<void*>(act.ptr<void>());
    int64_t a_batch = act.stride_elems(0);
    int64_t a_d = act.stride_elems(1);
    int64_t a_h = act.stride_elems(2);
    int64_t a_w = act.stride_elems(3);
    int64_t a_c = act.stride_elems(4);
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
        a_batch = int64_t(ID) * IH * DW_ * IC;
        a_d = int64_t(IH) * DW_ * IC;
        a_h = int64_t(DW_) * IC;
        a_w = IC;
        a_c = 1;
    }

    const QuantParams& qw = wgt.quant_params();
    const int64_t w_bytes = int64_t(OC) * 4;
    const int K = icg * KD * KH * KW;
    const int k_tiles = (K + 63) / 64;
    const int w_nblk = (ocg + 63) / 64;
    const int64_t pack_elems = int64_t(G) * k_tiles * w_nblk * 64 * 80;
    const int64_t sc_off = 0;
    const int64_t zp_off = qw.scale_data != nullptr ? (w_bytes + 15) / 16 * 16 : 0;
    const int64_t rb_off = (zp_off +
                            (qw.zero_point_data != nullptr ? (w_bytes + 15) / 16 * 16 : 0));
    const int64_t pack_off = (rb_off + w_bytes + 15) / 16 * 16;
    const int64_t arr_bytes = pack_off + pack_elems;
    DeviceWorkspace arr_ws = workspace_alloc(arr_bytes, stream);
    if (arr_ws.ptr == nullptr) {
        workspace_free(act_ws, stream);
        return Status::out_of_memory;
    }
    char* ap = static_cast<char*>(arr_ws.ptr);
    const float* d_sc = nullptr;
    const int32_t* d_zp = nullptr;
    if (qw.scale_data != nullptr) {
        cudaMemcpyAsync(ap + sc_off, qw.scale_data, size_t(OC) * 4, cudaMemcpyHostToDevice,
                        stream);
        d_sc = reinterpret_cast<const float*>(ap + sc_off);
    }
    if (qw.zero_point_data != nullptr) {
        cudaMemcpyAsync(ap + zp_off, qw.zero_point_data, size_t(OC) * 4,
                        cudaMemcpyHostToDevice, stream);
        d_zp = reinterpret_cast<const int32_t*>(ap + zp_off);
    }
    int32_t* const d_rb = reinterpret_cast<int32_t*>(ap + rb_off);
    int8_t* const d_panels = reinterpret_cast<int8_t*>(ap + pack_off);

    C3I8Geom g{};
    g.N = N; g.ID = ID; g.IH = IH; g.IW = DW_; g.IC = IC;
    g.OD = OD; g.OH = OH; g.OW = OW; g.OC = OC;
    g.G = G; g.icg = icg; g.ocg = ocg;
    g.KD = KD; g.KH = KH; g.KW = KW;
    g.SD = int(attrs.stride[0]); g.SH = int(attrs.stride[1]); g.SW = int(attrs.stride[2]);
    g.DD = int(attrs.dilation[0]); g.DH = int(attrs.dilation[1]); g.DW = int(attrs.dilation[2]);
    g.PD = int(attrs.padding[0]); g.PH = int(attrs.padding[1]); g.PW = int(attrs.padding[2]);
    g.in_batch = a_batch; g.in_d = a_d; g.in_h = a_h; g.in_w = a_w; g.in_c = a_c;
    g.out_batch = output.stride_elems(0);
    g.out_d = output.stride_elems(1);
    g.out_h = output.stride_elems(2);
    g.out_w = output.stride_elems(3);
    g.out_c = output.stride_elems(4);
    g.w_kd = wgt.stride_elems(0);
    g.w_kh = wgt.stride_elems(1);
    g.w_kw = wgt.stride_elems(2);
    g.w_ic = wgt.stride_elems(3);
    g.w_oc = wgt.stride_elems(4);
    g.M = OD * OH * OW;
    g.K = K;
    g.k_tiles = k_tiles;
    g.w_nblk = w_nblk;
    g.w_panel = d_panels;
    g.input = a_dev;
    g.output = output.ptr<void>();
    g.bias = bias != nullptr ? bias->ptr<void>() : nullptr;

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
    ax.r_b = d_rb;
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
        workspace_free(act_ws, stream);
        return qst;
    }

    {
        cudaMemsetAsync(d_rb, 0, size_t(OC) * 4, stream);
        C3I8PackGeom pg{};
        pg.W = static_cast<const int8_t*>(wgt.ptr<void>());
        pg.panels = d_panels;
        pg.rb = d_rb;
        pg.G = G; pg.icg = icg; pg.ocg = ocg; pg.oc = OC;
        pg.K = K; pg.kt = k_tiles; pg.nblk = w_nblk;
        pg.KD = KD; pg.KH = KH; pg.KW = KW;
        pg.w_kd = g.w_kd; pg.w_kh = g.w_kh; pg.w_kw = g.w_kw;
        pg.w_ic = g.w_ic; pg.w_oc = g.w_oc;
        const int64_t chunks = int64_t(G) * k_tiles * w_nblk * 64 * 4;
        int64_t nthreads = chunks > OC ? chunks : OC;
        unsigned blocks = unsigned((nthreads + 255) / 256);
        if (blocks > 65535) { blocks = 65535; }
        if (blocks == 0) { blocks = 1; }
        conv3d_i8_pack_kernel<<<blocks, 256, 0, stream>>>(pg);
    }

    using S = ConvShapeI8;
    const dim3 grid(static_cast<unsigned>((g.M + S::BM - 1) / S::BM),
                    static_cast<unsigned>((ocg + S::BN - 1) / S::BN),
                    static_cast<unsigned>(N * G));
    if (grid.z > 65535) {
        workspace_free(arr_ws, stream);
        workspace_free(act_ws, stream);
        return Status::unsupported;
    }
    int kv = 1;
    {
        auto ok = [&](int v) {
            if (v > 1) {
                if (icg % v != 0 || a_c != 1) { return false; }
                if ((reinterpret_cast<uintptr_t>(a_dev) % unsigned(v)) != 0) { return false; }
                if ((a_batch % v) != 0 || (a_d % v) != 0 || (a_h % v) != 0 ||
                    (a_w % v) != 0) { return false; }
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
        case 16: st = launch_conv3d_i8<S, uint8_t, 16>(g, grid, stream); break;
        case 8: st = launch_conv3d_i8<S, uint8_t, 8>(g, grid, stream); break;
        case 4: st = launch_conv3d_i8<S, uint8_t, 4>(g, grid, stream); break;
        default: st = launch_conv3d_i8<S, uint8_t, 1>(g, grid, stream); break;
        }
    } else {
        switch (kv) {
        case 16: st = launch_conv3d_i8<S, int8_t, 16>(g, grid, stream); break;
        case 8: st = launch_conv3d_i8<S, int8_t, 8>(g, grid, stream); break;
        case 4: st = launch_conv3d_i8<S, int8_t, 4>(g, grid, stream); break;
        default: st = launch_conv3d_i8<S, int8_t, 1>(g, grid, stream); break;
        }
    }
    workspace_free(arr_ws, stream);
    workspace_free(act_ws, stream);
    return st;
}

} // anonymous namespace

Status conv3d_i8_cuda(const Conv3DAttributes& attrs, TensorView& output,
                      std::span<const TensorView> inputs, const ComputeContext& ctx) {
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    return conv3d_i8_cuda_impl(attrs, output, inputs, ctx);
}

} // namespace nnops::backend::cuda
