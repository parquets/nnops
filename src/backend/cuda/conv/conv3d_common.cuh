#pragma once
/// @file conv3d_common.cuh
/// @brief The 3-D convolution family's kernels: one implicit GEMM over the
///        output-voxel axis, with the transposed pose as a gather predicate.
///
/// Conv3D and TransposeConv3D are the same product. Both write an output voxel
/// from a reduction over (ic, kd, kh, kw); the difference is which input voxel
/// a (voxel, tap) pair names — Conv3D strides forward from the output position,
/// TransposeConv3D divides (o + pad − k·dil) by the stride and drops the taps
/// that do not divide. Everything else — the operand walks, the panel fills,
/// the epilogue — is shared, so it is one kernel with a template flag.
///
/// M is the output-voxel axis, N the output channels of one group, K the
/// reduction IC/G·KD·KH·KW. One block owns 64 voxels and 64 or 128 channels and
/// steps the reduction a stage of k at a time through a cp.async ring, so the
/// gather of stage t+1 runs under the MMA of stage t.
///
/// The mainloops are the GEMM engine's, not this file's: `f32_gemm_tile` on a
/// padded panel pair for f32, `f16_gemm_tile` on the swizzled pair for the
/// 16-bit dtypes. Both take the panels in their own layouts, which is what lets
/// a gathered fill sit where the dense GEMM's cp.async copy sits.
///
/// **The gather is the whole cost.** On a 27-tap 128-channel video plane
/// (8x32x32x128) the kernel reads 15.6k GFLOPS with the fill, 23.2k with the
/// fill's copies made free, and a dense GEMM of the same M, N and K reads 28.7k
/// — so the gather is a 1.5x and the shape's MMA ceiling a further 1.2x. Four
/// things keep it off the critical path:
///
/// - **One thread per (tap, channel run), walking the voxel rows.** A tap's
///   channels are contiguous in NDHWC, so the run is one 16 B vector — four
///   channels for f32, eight for the 16-bit dtypes — one address computation,
///   one bounds test, one cp.async or one zero store.
/// - **No division in the stage loop.** Decoding k into (kd, kh, kw, ic) is
///   three divisions by runtime values, and the fill pays one decode a thread a
///   stage for one or two copies. The tap index comes from a walk instead (an
///   add, a compare and a rare subtraction) and the tap's own numbers from a
///   small shared table built once a block: stubbing the decode out was worth
///   1.48x, and the pair that replaced it 1.32x end to end.
/// - **The per-row coordinates live in a half-word row table**, built once a
///   block, with the pose's own head of the source index. Its size is what
///   decides whether the tap table fits beside it inside three resident blocks.
/// - **The B fill's fast axis is n, not k**, so a warp's copies are one
///   contiguous run of the weight. TransposeConv3D's own weight order has the
///   tap axes innermost, so its entry transposes the weight once a call into
///   Conv3D's DHWIO order and the same 16 B path takes over (3x on a 2x
///   upsampling).

#include "backend/cuda/cuda_common.cuh"
#include "backend/cuda/matmul/gemm_common.cuh" // device_sm_count, the tile picker's wave
#include "backend/cuda/matmul/matmul_epilogue.cuh" // gemm_apply_activation
#include "backend/cuda/matmul/matmul_f16.cuh"
#include "backend/cuda/matmul/matmul_f32.cuh"
#include "backend/cuda/matmul/ptx.h"
#include "backend/cuda/epi_quant.h"
#include "backend/cuda/conv/conv_epilogue.cuh"
#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/detail/padding.hpp"

#include <climits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

namespace nnops::backend::cuda::conv3d {

/// The f32 tile: 64 voxels by 64 channels, an 8x8 lane tile, four warps, 16 k a
/// stage, two stages, three resident blocks at 29 KB of panels. Its height is
/// the voxel count a block owns and it is what the grid tail is made of: a
/// mid-size plane is 2.25 waves of a 64-row tile and 1.1 of a 128-row one, so
/// the shorter block wins 1.05x on a video plane — and it ties transposed, where
/// the taller tile used to pay for the gather's division, now gone.
using C3ShapeF = F32TileShape<4, 8, 2, 2, 16, 2, 4, 8, 4, 3>;
/// The transposed pose reads the same tile. It wanted a warp row more while its
/// gather divided the source index; the residue table and the walk replaced that
/// division, and the taller tile is now a wave-quantization loss instead.
using C3ShapeFT = F32TileShape<4, 8, 2, 2, 16, 2, 4, 8, 4, 3>;
/// The 16-bit tile: the same 64 by 64 output block, eight warps, 64 k a stage on
/// the m16n8k16 atom, three resident blocks.
using C3ShapeH = F16TileShape<32, 16, 2, 4, 64, 2, 1, false, 3>;
/// The wide 16-bit tile: the same 64-voxel row block over twice the channels on a
/// 32x32 warp tile. The A gather is paid per n block, so a group that covers 128
/// channels halves it, and the k stage drops to 32 to keep three resident blocks
/// (24 KB of panels). Measured 1.06-1.23x forward and 1.07-1.20x transposed
/// against the narrow tile on a 128-channel group; at 64 channels it loses 0.5x,
/// where the extra half of the tile is padding.
using C3ShapeHW = F16TileShape<32, 32, 2, 4, 32, 2, 1, false, 3>;
/// Both axes at once: 128 voxels by 128 channels from sixteen 32x32 warps in one
/// block, the 64 KB k stage. Both operands are re-read once per tile of the
/// other axis, so this is the only shape that halves both: measured 1.09-1.24x
/// over the 64-voxel tile on every grid deep enough to fill the machine. It is
/// the tile `conv2d` could not have -- there a warp needed 16 atoms and the f16
/// sum's f32 carry did not fit 128 registers, while sixteen warps of eight atoms
/// carry 48. One block a SM is the cost, which is the same sixteen warps a SM the
/// two-block tiles leave. Its k32 twin (0.86-0.95x), a third stage (a tie), the
/// 128x64 voxel tile (0.44-0.75x) and a two-block chunked fold that accumulated
/// through the output plane (0.47-0.66x) were all measured and lost.
using C3ShapeHBD = F16TileShape<32, 32, 4, 4, 64, 2, 1, false, 1>;

/// Whether a group of `ocg` output channels takes the wide tile. Measured on
/// sm_86: 128 channels 1.06-1.27x and 96 1.14-1.17x, while 64 loses 0.47-0.50x.
/// The line is where the narrow tile would need a second block anyway — past it
/// both tiles pad the same channel count, and the wide one has the better reuse.
constexpr bool c3_wide16(int ocg) { return ocg > 64; }
/// The 16-bit tile's geometry for the tile a call picked, for the host's grid.
constexpr int c3_bm16(int tile)
{
    return tile == 1 ? C3ShapeHW::BM : tile == 2 ? C3ShapeHBD::BM : C3ShapeH::BM;
}
constexpr int c3_bn16(int tile)
{
    return tile == 1 ? C3ShapeHW::BN : tile == 2 ? C3ShapeHBD::BN : C3ShapeH::BN;
}

/// The tile an element type runs: the host's grid and the kernel's block both
/// read it here, so a shape is one place.
template <class Elem, bool TRANS> struct C3ShapeOf {
    using type = std::conditional_t<sizeof(Elem) == 4,
                                    std::conditional_t<TRANS, C3ShapeFT, C3ShapeF>, C3ShapeH>;
};
/// The tile a (dtype, pose) pair runs.
template <class Elem, bool TRANS> using C3Shape = typename C3ShapeOf<Elem, TRANS>::type;
/// The tile's geometry, for the host's grid.
template <class Elem, bool TRANS> constexpr int c3_bm()
{
    return C3Shape<Elem, TRANS>::BM;
}
template <class Elem, bool TRANS> constexpr int c3_bn()
{
    return C3Shape<Elem, TRANS>::BN;
}
/// One 3-D convolution's geometry, strides and epilogue. The input points at its
/// batch slice and the output at its batch·group slice; the weight at the
/// group's base. Every gather offset is 32-bit, which the host guarantees by
/// refusing a slice whose span leaves the int range.
struct C3Params {
    int id = 0, ih = 0, iw = 0, ic = 0;
    int od = 0, oh = 0, ow = 0, oc = 0;
    int kd = 1, kh = 1, kw = 1;
    int sd = 1, sh = 1, sw = 1;
    int dd = 1, dh = 1, dw = 1;
    int pd = 0, ph = 0, pw = 0;
    int icg = 1, ocg = 1, groups = 1;

    int64_t m = 0; ///< OD·OH·OW: the M axis of one batch·group slice
    int64_t in_batch = 0, in_d = 0, in_h = 0, in_w = 0, in_c = 0;
    int64_t out_batch = 0, out_d = 0, out_h = 0, out_w = 0, out_c = 0;
    int64_t w_kd = 0, w_kh = 0, w_kw = 0, w_ic = 0, w_oc = 0;
    int64_t w_group = 0; ///< element stride between groups

    const void* in = nullptr;
    const void* w = nullptr;
    /// A prepacked 16-bit B panel blob ([group][k tile][n block][BK x BN] in
    /// the shared panel's swizzled order), or null for the raw weight gather.
    const void* w_panel = nullptr;
    void* out = nullptr;
    const void* bias = nullptr;

    float min_clip = -3.4e38f, max_clip = 3.4e38f;
    QdqStage qdq;
    float ep_alpha = 0.0f, ep_beta = 1.0f;
    EpilogueActivateType ep = EpilogueActivateType::None;
    EpilogueQuantType ep_quant = EpilogueQuantType::None;
    const float* ep_quant_scales = nullptr;
    const int32_t* ep_quant_zp = nullptr;
    int ep_quant_count = 0;
    float ep_quant_scale0 = 1.0f;
    int32_t ep_quant_zp0 = 0;
    int add_to = 0, pre_act = 0;
    /// 16 B copies are legal: the activation's tap run and the weight's output
    /// channel run are each contiguous and aligned.
    int fill_vec = 0, w_vec = 0;
};

/// The geometry, the epilogue and the addressing both 3-D poses fill from their
/// operator attributes. The weight orders carry the group's channel counts on
/// different axes, so `icg`/`ocg` are the caller's; 0 derives it from the
/// geometry (and a zero group count then falls through to the validation).
template <class Attrs>
inline void c3_fill_geometry(C3Params& p, const Attrs& attrs, const TensorView& act,
                             const TensorView& wgt, TensorView& output, const TensorView* bias,
                             int icg, int ocg)
{
    p.id = static_cast<int>(act.shape(1));
    p.ih = static_cast<int>(act.shape(2));
    p.iw = static_cast<int>(act.shape(3));
    p.ic = static_cast<int>(act.shape(4));
    p.od = static_cast<int>(output.shape(1));
    p.oh = static_cast<int>(output.shape(2));
    p.ow = static_cast<int>(output.shape(3));
    p.oc = static_cast<int>(output.shape(4));

    p.kd = static_cast<int>(attrs.kernel_size[0]);
    p.kh = static_cast<int>(attrs.kernel_size[1]);
    p.kw = static_cast<int>(attrs.kernel_size[2]);
    p.sd = static_cast<int>(attrs.stride[0]);
    p.sh = static_cast<int>(attrs.stride[1]);
    p.sw = static_cast<int>(attrs.stride[2]);
    p.dd = static_cast<int>(attrs.dilation[0]);
    p.dh = static_cast<int>(attrs.dilation[1]);
    p.dw = static_cast<int>(attrs.dilation[2]);
    p.pd = static_cast<int>(pad_begin(attrs, 0));
    p.ph = static_cast<int>(pad_begin(attrs, 1));
    p.pw = static_cast<int>(pad_begin(attrs, 2));

    p.groups = static_cast<int>(attrs.groups);
    p.icg = icg > 0 ? icg : (p.groups > 0 ? p.ic / p.groups : 0);
    p.ocg = ocg > 0 ? ocg : (p.groups > 0 ? p.oc / p.groups : 0);
    p.m = int64_t(p.od) * p.oh * p.ow;

    p.in_batch = act.stride_elems(0);
    p.in_d = act.stride_elems(1);
    p.in_h = act.stride_elems(2);
    p.in_w = act.stride_elems(3);
    p.in_c = act.stride_elems(4);
    p.out_batch = output.stride_elems(0);
    p.out_d = output.stride_elems(1);
    p.out_h = output.stride_elems(2);
    p.out_w = output.stride_elems(3);
    p.out_c = output.stride_elems(4);

    p.in = act.ptr<void>();
    p.w = wgt.ptr<void>();
    p.out = output.ptr<void>();
    p.bias = bias != nullptr ? bias->ptr<void>() : nullptr;

    p.ep = attrs.epilogue.type;
    p.ep_alpha = attrs.epilogue.alpha;
    p.ep_beta = attrs.epilogue.beta;
    p.min_clip = attrs.epilogue.min_clip;
    p.max_clip = attrs.epilogue.max_clip;
    p.qdq = make_qdq_stage(attrs.epilogue);
    p.add_to = attrs.add_to ? 1 : 0;
    // Only TransposeConv3D exposes the pre-activation order; Conv3D has one.
    if constexpr (requires { attrs.residual_pre_activation; }) {
        p.pre_act = (attrs.add_to && attrs.residual_pre_activation) ? 1 : 0;
    }
}

/// The bounds the gather's 32-bit offsets and the grid share: a non-empty
/// reduction, every slice span inside the int range, and the batch·group z axis
/// inside 16 bits.
inline bool c3_geometry_ok(const C3Params& p, int64_t batch) noexcept
{
    const int64_t k = int64_t(p.icg) * p.kd * p.kh * p.kw;
    return p.icg > 0 && p.ocg > 0 && p.m > 0 && k > 0 && k <= INT_MAX && p.groups > 0 &&
           p.kd > 0 && p.kh > 0 && p.kw > 0 && p.sd > 0 && p.sh > 0 && p.sw > 0 && p.dd > 0 &&
           p.dh > 0 && p.dw > 0 && batch * p.groups <= 65535 &&
           int64_t(p.id) * p.in_d <= (int64_t(1) << 30) &&
           int64_t(p.ih) * p.in_h <= (int64_t(1) << 30) &&
           int64_t(p.ic) * p.in_c <= (int64_t(1) << 30) &&
           int64_t(p.od) * p.out_d <= (int64_t(1) << 30) &&
           int64_t(p.oc) * p.out_c <= (int64_t(1) << 30);
}

/// The row table's numbers are 16-bit, so a geometry whose pose head or tap
/// displacement leaves that range is refused rather than truncated. The head is
/// o·s − p at most and a tap's displacement k·d, both hundreds on a real volume;
/// the guard is what lets the table be sized in half words, which is what keeps
/// the f16 tile inside three resident blocks alongside the tap table below.
///
/// The transposed pose stores the head's quotient rather than the head, and its
/// residue leans on `o + p ≥ 0` for truncation to be the floor: a negative
/// padding there is refused, where the forward pose only has to fit it.
template <bool TRANS> inline bool c3_rows_fit(const C3Params& p) noexcept
{
    constexpr int64_t kMax = 30000;
    if ((TRANS && (p.pd < 0 || p.ph < 0 || p.pw < 0)) || p.sd > kMax || p.sh > kMax ||
        p.sw > kMax || int64_t(p.kd) * p.dd > kMax || int64_t(p.kh) * p.dh > kMax ||
        int64_t(p.kw) * p.dw > kMax) {
        return false;
    }
    const auto head_ok = [](int64_t head) { return head >= -kMax && head <= kMax; };
    return head_ok(int64_t(p.od) * p.sd - p.pd) && head_ok(int64_t(p.oh) * p.sh - p.ph) &&
           head_ok(int64_t(p.ow) * p.sw - p.pw);
}

/// The tile's voxel coordinates, one a row of the tile, filled once a block:
/// the gather walks rows the compute does not own, so they live in shared
/// memory rather than in the compute's registers.
///
/// The forward pose stores the head of the source index, `o·s − p`, so a tap
/// only adds its own k·d and `inbase` folds the base in once a row. The
/// transposed pose stores the head's quotient and residue by the stride instead,
/// because its tap test divides: `o + p − k·d` is divisible exactly when the
/// residue equals the tap's own, and the quotient is then one subtraction. Both
/// are half words. `past` is the row past the end of the slice, which is the
/// block's last tile of voxels. A pose carries only the columns it reads; the
/// others cost one entry.
///
/// The output offset is not here: the epilogue decodes it from the row index it
/// already has, which is two divisions a lane once a block against four bytes a
/// row of shared memory that three resident blocks cannot spare.
template <int BM, bool TRANS> struct C3RowTable {
    /// Forward: the source head `d/h/w`. Transposed: its quotient by the stride.
    int16_t a[BM], b[BM], c[BM];
    /// Transposed: the head's residue by the stride, one an axis.
    int16_t d[TRANS ? BM : 1], e[TRANS ? BM : 1], f[TRANS ? BM : 1];
    /// Forward: the head's base in the source slice.
    int32_t inbase[TRANS ? 1 : BM];
    /// 0 when the row is past the end of the slice.
    uint8_t past[BM];
};

template <bool TRANS, int BM>
__device__ __forceinline__ void c3_row_table(C3RowTable<BM, TRANS>& t, const C3Params& p,
                                             int64_t m0, int tid) noexcept
{
    if (tid >= BM) {
        return;
    }
    const int64_t v = m0 + tid;
    if (v >= p.m) {
        t.a[tid] = t.b[tid] = t.c[tid] = 0;
        t.past[tid] = 1;
        if constexpr (TRANS) {
            t.d[tid] = t.e[tid] = t.f[tid] = 0;
        } else {
            t.inbase[tid] = 0;
        }
        return;
    }
    t.past[tid] = 0;
    const int64_t ow = v % p.ow;
    const int64_t r = v / p.ow;
    const int od = static_cast<int>(r / p.oh);
    const int oh = static_cast<int>(r % p.oh);
    if constexpr (!TRANS) {
        t.a[tid] = static_cast<int16_t>(od * p.sd - p.pd);
        t.b[tid] = static_cast<int16_t>(oh * p.sh - p.ph);
        t.c[tid] = static_cast<int16_t>(static_cast<int>(ow) * p.sw - p.pw);
        t.inbase[tid] = static_cast<int32_t>(int64_t(t.a[tid]) * p.in_d +
                                             int64_t(t.b[tid]) * p.in_h +
                                             int64_t(t.c[tid]) * p.in_w);
    } else {
        // o + p ≥ 0, and the divisor is positive, so truncation is the floor.
        const int d0 = od + p.pd, h0 = oh + p.ph, w0 = static_cast<int>(ow) + p.pw;
        t.a[tid] = static_cast<int16_t>(d0 / p.sd);
        t.b[tid] = static_cast<int16_t>(h0 / p.sh);
        t.c[tid] = static_cast<int16_t>(w0 / p.sw);
        t.d[tid] = static_cast<int16_t>(d0 % p.sd);
        t.e[tid] = static_cast<int16_t>(h0 % p.sh);
        t.f[tid] = static_cast<int16_t>(w0 % p.sw);
    }
}

/// The largest tap list the shared table holds: a 3x3x3 kernel, the deepest a
/// 3-D convolution usually runs. A deeper one decodes per stage instead.
constexpr int kC3TapMax = 27;

/// One tap's numbers, computed once a block rather than once a thread a stage.
/// The forward pose needs the tap's displacement in each axis and the linear
/// source offset those displacements add; the transposed pose needs each
/// displacement split into its quotient and residue by the stride. Both need the
/// tap's base in the weight, which is the five-stride sum without the output
/// channel.
template <bool TRANS> struct C3Tap;
template <> struct C3Tap<false> {
    int32_t isrc; ///< kd·d·in_d + kh·d·in_h + kw·d·in_w
    int32_t woff; ///< kd·w_kd + kh·w_kh + kw·w_kw
    int16_t td, th, tw;
};
template <> struct C3Tap<true> {
    int32_t woff;
    int16_t ad, bd, ah, bh, aw, bw;
};

template <bool TRANS> struct C3TapTab {
    C3Tap<TRANS> t[kC3TapMax];
    int used; ///< 0 when the geometry's tap list is longer than the table
    int n;
};

/// One tap's numbers from its index: the k index decoded twice (tap·KW + kh),
/// which is what the table exists to keep out of the stage loop.
template <bool TRANS>
__device__ __forceinline__ C3Tap<TRANS> c3_tap_compute(const C3Params& p, int tap) noexcept
{
    const int kd = tap / (p.kh * p.kw);
    const int r = tap - kd * p.kh * p.kw;
    const int kh = r / p.kw;
    const int kw = r - kh * p.kw;
    const int dd = kd * p.dd, dh = kh * p.dh, dw = kw * p.dw;
    C3Tap<TRANS> out{};
    out.woff = static_cast<int32_t>(int64_t(kd) * p.w_kd + int64_t(kh) * p.w_kh +
                                    int64_t(kw) * p.w_kw);
    if constexpr (!TRANS) {
        out.td = static_cast<int16_t>(dd);
        out.th = static_cast<int16_t>(dh);
        out.tw = static_cast<int16_t>(dw);
        out.isrc = static_cast<int32_t>(int64_t(dd) * p.in_d + int64_t(dh) * p.in_h +
                                        int64_t(dw) * p.in_w);
    } else {
        const int ad = dd / p.sd, ah = dh / p.sh, aw = dw / p.sw;
        out.ad = static_cast<int16_t>(ad);
        out.ah = static_cast<int16_t>(ah);
        out.aw = static_cast<int16_t>(aw);
        out.bd = static_cast<int16_t>(dd - ad * p.sd);
        out.bh = static_cast<int16_t>(dh - ah * p.sh);
        out.bw = static_cast<int16_t>(dw - aw * p.sw);
    }
    return out;
}

/// The clamp is what makes an overrun stage safe: the fill's pipeline primes one
/// k tile past the end, and with no k tail to predicate (see `c3_fill_a`'s
/// `FullK`) its copies must still name a tap the weight and activation hold --
/// index 0 does, and the panel it lands in is never read by the mainloop.
template <bool TRANS>
__device__ __forceinline__ C3Tap<TRANS> c3_tap_at(const C3TapTab<TRANS>& tab, const C3Params& p,
                                                  int tap) noexcept
{
    const int idx = tap < tab.n ? tap : 0;
    if (tab.used) {
        return tab.t[idx];
    }
    return c3_tap_compute<TRANS>(p, idx);
}

/// Built once a block, before the barrier that publishes it. No default member
/// initializers: a function-scope `__shared__` of a type that has them is a
/// dynamic initialization nvcc can only warn about.
template <bool TRANS>
__device__ __forceinline__ void c3_tap_table(C3TapTab<TRANS>& tab, const C3Params& p,
                                             int tid) noexcept
{
    const int taps = p.kd * p.kh * p.kw;
    tab.used = taps <= kC3TapMax ? 1 : 0;
    tab.n = taps;
    if (tab.used && tid < taps) {
        tab.t[tid] = c3_tap_compute<TRANS>(p, tid);
    }
}

/// One fill thread's place in the reduction: the tap its k names and the channel
/// inside that tap. A stage is one step of BK on the k, which the channel takes
/// as `q` whole groups plus the remainder `r` — one add, one compare, and a
/// subtraction when the group boundary is crossed. `q` and `r` are the only
/// divisions this costs, and they are a thread once a block.
struct C3Walk {
    int tap = 0;
    int ic = 0;
    int q = 0;  ///< whole groups a stage steps over
    int r = 0;  ///< the remainder of that step
};

__device__ __forceinline__ void c3_walk_init(const C3Params& p, int k, int step,
                                             C3Walk& w) noexcept
{
    w.tap = k / p.icg;
    w.ic = k - w.tap * p.icg;
    w.q = step / p.icg;
    w.r = step - w.q * p.icg;
}

__device__ __forceinline__ void c3_walk_advance(const C3Params& p, C3Walk& w) noexcept
{
    w.ic += w.r;
    w.tap += w.q;
    if (w.ic >= p.icg) {
        w.ic -= p.icg;
        ++w.tap;
    }
}

/// A fill thread's first k: one channel run on the vector path, one k on the
/// element path — the same split `c3_fill_a` makes.
template <class Elem, int BK>
__device__ __forceinline__ int c3_fill_k_offset(const C3Params& p, int tid) noexcept
{
    constexpr int CH = 16 / int(sizeof(Elem));
    return p.fill_vec ? (tid % (BK / CH)) * CH : tid % BK;
}

/// The k rows a B fill thread owns: BK over the rows one pass covers.
template <class Elem, int BK, int BN, int THREADS>
constexpr int c3_b_walks()
{
    constexpr int CH = 16 / int(sizeof(Elem));
    return BK / (THREADS / (BN / CH));
}

/// The B fill's walk states, one a k row its thread copies.
template <class Elem, int BK, int BN, int THREADS>
__device__ __forceinline__ void c3_walk_b_init(const C3Params& p, C3Walk* w, int tid) noexcept
{
    constexpr int CH = 16 / int(sizeof(Elem));
    constexpr int kRowsPerPass = THREADS / (BN / CH);
    const int first = tid / (BN / CH);
    for (int i = 0; i < c3_b_walks<Elem, BK, BN, THREADS>(); ++i) {
        c3_walk_init(p, first + i * kRowsPerPass, BK, w[i]);
    }
}

/// The output element's offset for a voxel row: the decode the row table used to
/// carry, run once a lane at the end of the block.
__device__ __forceinline__ int64_t c3_obase(const C3Params& p, int64_t m) noexcept
{
    const int64_t ow = m % p.ow;
    const int64_t r = m / p.ow;
    const int64_t oh = r % p.oh;
    const int64_t od = r / p.oh;
    return od * p.out_d + oh * p.out_h + ow * p.out_w;
}

/// The three panel indexers the fills write through, in the layouts the two GEMM
/// tiles read. f32's panels are padded `[m][k]` / `[k][n]`; the 16-bit ones are
/// swizzled, which costs no padding bytes at all.
template <int LDA> struct C3PanelF {
    float* base;
    __device__ __forceinline__ float& operator()(int row, int col) const noexcept
    {
        return base[row * LDA + col];
    }
};

template <class S, class Elem> struct C3PanelA {
    Elem* base;
    __device__ __forceinline__ Elem& operator()(int row, int col) const noexcept
    {
        return base[f16_swz<S>(row, col)];
    }
};

template <class S, class Elem> struct C3PanelB {
    Elem* base;
    __device__ __forceinline__ Elem& operator()(int row, int col) const noexcept
    {
        return base[f16_swz_n<S>(row, col)];
    }
};

/// Gather one A stage: BM voxels by BK k, one thread per (tap, channel run)
/// walking the voxel rows, so the tap decodes once and its bounds test is the
/// only per-row work. A 16 B run of `CH` channels starting at `col` is `CH`
/// contiguous panel elements, which is what makes the vector copy legal; a
/// geometry whose group holds fewer than `CH` channels — or a run that would
/// straddle two taps — takes the element path, where a thread owns a single k
/// and the tap still decodes once.
///
/// A rejected tap is one 16 B zero store on the vector path, not one store a
/// channel: in the transposed pose at stride two, seven taps in eight are
/// rejected, so that store *is* the fill there.
///
/// The tap comes out of the walk and the table rather than a decode: the k index
/// is three divisions by runtime values, and the fill spends one such decode a
/// thread a stage on one or two 16 B copies. Stubbing the decode out was worth
/// 1.48x on a 27-tap 128-channel plane.
template <class Elem, int BK, int BM, int THREADS, bool TRANS, bool Interior, bool FullK,
          class At>
__device__ __forceinline__ C3Walk c3_fill_a(const C3Params& p, At at,
                                            const C3RowTable<BM, TRANS>& rows,
                                            const C3TapTab<TRANS>& tab, C3Walk walk, int64_t k0,
                                            const Elem* in, int tid, int64_t K) noexcept
{
    constexpr int CH = 16 / int(sizeof(Elem)); // one 16 B vector of k
    using Vec = std::conditional_t<sizeof(Elem) == 2, uint4, float4>;
    const int in_d = static_cast<int>(p.in_d), in_h = static_cast<int>(p.in_h);
    const int in_w = static_cast<int>(p.in_w);
    const bool vec = p.fill_vec != 0;

    // One k a thread on the element path, one channel run a thread on the vector
    // path; `span` is how many panel elements that thread writes a row.
    const int col = vec ? tid % (BK / CH) : tid % BK;
    const int first = vec ? col * CH : col;
    const int span = vec ? CH : 1;
    constexpr int kRowsV = THREADS / (BK / CH);
    constexpr int kRowsE = THREADS / BK;
    const int rowsPerPass = vec ? kRowsV : kRowsE;
    constexpr bool kRowLoop = BM % kRowsV == 0 && kRowsV <= BM;

    const int k = static_cast<int>(k0) + first;
    const bool k_ok = FullK || k < K;
    // The tap's numbers, from the walk's index and the table (or, past the
    // table's 27 taps, computed from that index).
    int dd = 0, dh = 0, dw = 0, tap_off = 0;
    int ch_off = 0;
    int ad = 0, bd = 0, ah = 0, bh = 0, aw = 0, bw = 0;
    const C3Tap<TRANS> t = c3_tap_at(tab, p, walk.tap);
    ch_off = walk.ic;
    c3_walk_advance(p, walk);
    if constexpr (!TRANS) {
        dd = t.td;
        dh = t.th;
        dw = t.tw;
        tap_off = t.isrc;
    } else {
        ad = t.ad;
        bd = t.bd;
        ah = t.ah;
        bh = t.bh;
        aw = t.aw;
        bw = t.bw;
    }
    const Vec zero = {};

    // The whole-block interior tile whose reduction ends on a k-tile boundary is
    // the production pose, and there the gather is at its cheapest: every copy is
    // unconditional, and when a fill pass is a whole number of eight-row swizzle
    // groups (`kRowLoop`) the panel's chunk index is the same for all of a
    // thread's rows, so the trip count unrolls to two address adds and a copy.
    if constexpr (Interior && FullK && kRowLoop) {
        if (vec) {
            const int rowStart = tid / (BK / CH);
#pragma unroll
            for (int i = 0; i < BM / kRowsV; ++i) {
                const int row = rowStart + i * kRowsV;
                cp_async_ca_16B(&at(row, first), in + rows.inbase[row] + tap_off + ch_off);
            }
            return walk;
        }
    }
    for (int row = tid / (vec ? (BK / CH) : BK); row < BM; row += rowsPerPass) {
        int off = -1;
        // `Interior` is the whole block's verdict (see the kernel): every row's
        // 27 taps read inside the volume, so the per-row test is dead and the
        // row's address is its base plus the tap's displacement. Only the k tail
        // survives, and it is uniform.
        if constexpr (Interior) {
            off = k_ok ? rows.inbase[row] + tap_off + ch_off : -1;
        } else if (k_ok && !rows.past[row]) {
            if constexpr (!TRANS) {
                const int id = rows.a[row] + dd;
                const int ih = rows.b[row] + dh;
                const int iw = rows.c[row] + dw;
                if (unsigned(id) < unsigned(p.id) && unsigned(ih) < unsigned(p.ih) &&
                    unsigned(iw) < unsigned(p.iw)) {
                    off = rows.inbase[row] + tap_off + ch_off;
                }
            } else {
                // o + p − k·d must divide by the stride; the quotient is i.
                if (rows.d[row] == bd && rows.e[row] == bh && rows.f[row] == bw) {
                    const int id = rows.a[row] - ad;
                    const int ih = rows.b[row] - ah;
                    const int iw = rows.c[row] - aw;
                    if (unsigned(id) < unsigned(p.id) && unsigned(ih) < unsigned(p.ih) &&
                        unsigned(iw) < unsigned(p.iw)) {
                        off = id * in_d + ih * in_h + iw * in_w + ch_off;
                    }
                }
            }
        }
        if (vec) {
            // The rejected tap is the copy's own zero fill (src-size 0), not a
            // branch and a 16 B store: in the transposed pose at stride two that
            // store was most of the fill.
            cp_async_ca_16B_pred(&at(row, first), off >= 0 ? in + off : in, off >= 0);
            continue;
        }
        for (int c = 0; c < span; ++c) {
            at(row, first + c) = off >= 0 ? in[off + c] : static_cast<Elem>(0);
        }
    }
    return walk;
}

/// Gather one B stage: BK k by BN output channels. A thread owns one k, so its
/// tap decodes once and the channel runs walk. Conv3D's DHWIO weight has the
/// output channel innermost, so a run is one 16 B copy; TransposeConv3D's own
/// order puts the tap axes innermost, which is why its entry hands this fill a
/// weight packed into that order and `w_vec` is the same test Conv3D's is.
///
/// `walk` is one state a k row this thread copies: they advance in lockstep with
/// the stage, so they are kept together.
template <class Elem, int BK, int BN, int THREADS, bool TRANS, bool FullK, class At>
__device__ __forceinline__ void c3_fill_b(const C3Params& p, At at, int n0, int64_t k0,
                                          const Elem* w, const C3TapTab<TRANS>& tab,
                                          C3Walk* walk, int tid, int64_t K) noexcept
{
    constexpr int CH = 16 / int(sizeof(Elem));
    constexpr int kCols = BN / CH;
    constexpr int kRowsPerPass = THREADS / kCols;
    static_assert(kRowsPerPass <= BK && BK % kRowsPerPass == 0,
                  "a fill pass must divide the k stage and stay inside it");

    // The channel run is the fast axis, so a warp's copies are one contiguous
    // run of the weight — the row is what walks, one k at a time.
    const int nr = tid % kCols;
    const int n = n0 + nr * CH;
    constexpr int kSteps = BK / kRowsPerPass;
    int krow = tid / kCols;
#pragma unroll
    for (int row = 0; row < kSteps; ++row, krow += kRowsPerPass) {
        const int k = static_cast<int>(k0) + krow;
        const int koff = walk[row].ic * static_cast<int>(p.w_ic) +
                        c3_tap_at(tab, p, walk[row].tap).woff;
        c3_walk_advance(p, walk[row]);
        // A reduction that ends on a k-tile boundary has no k tail to zero-fill;
        // the pipeline's one overrun stage then copies a tap the mainloop never
        // reads, which the tap index's clamp makes a valid address.
        const bool k_ok = FullK || k < K;
        if (p.w_vec && n + CH <= p.ocg) {
            // The k tail is the copy's own zero fill; the *n* tail is not -- its
            // run holds real channels past `ocg`, so it stays on the element
            // path below (an all-zero 16 B copy loses them).
            if constexpr (FullK) {
                cp_async_ca_16B(&at(krow, nr * CH), w + koff + int64_t(n) * p.w_oc);
            } else {
                cp_async_ca_16B_pred(&at(krow, nr * CH),
                                     k_ok ? w + koff + int64_t(n) * p.w_oc : w, k_ok);
            }
            continue;
        }
        for (int c = 0; c < CH; ++c) {
            at(krow, nr * CH + c) = (k_ok && n + c < p.ocg)
                                        ? w[koff + int64_t(n + c) * p.w_oc]
                                        : static_cast<Elem>(0);
        }
    }
}

/// Pack the weight once a call into B panels in the shared-memory swizzled
/// order: [group][k tile][n block][BK x BN]. A block's B fill then becomes a
/// linear 16 B copy instead of a per-k tap decode and stride walk, which is what
/// the raw weight pays on every block and every stage. `p.w_*` still describe
/// the source order, so both poses (DHWIO and the transposed filter) pack
/// through the same kernel.
template <class S, class Elem>
__global__ void c3_pack_weight_panel_kernel(C3Params p, Elem* __restrict__ dst)
{
    static_assert(sizeof(Elem) == 2, "the swizzled B panel is the 16-bit layout");
    constexpr int BK = S::BK, BN = S::BN;
    constexpr int CH = 16 / int(sizeof(Elem));
    constexpr int kCols = BN / CH;
    const int64_t K = int64_t(p.icg) * p.kd * p.kh * p.kw;
    const int k_tiles = int((K + BK - 1) / BK);
    const int nblk = (p.ocg + BN - 1) / BN;
    const int64_t total = int64_t(p.groups) * k_tiles * nblk * int64_t(BK) * kCols;
    const Elem* src = static_cast<const Elem*>(p.w);
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += int64_t(gridDim.x) * blockDim.x) {
        int64_t r = idx;
        const int nc = int(r % kCols);
        r /= kCols;
        const int krow = int(r % BK);
        r /= BK;
        const int nb = int(r % nblk);
        r /= nblk;
        const int kt = int(r % k_tiles);
        r /= k_tiles;
        const int g = int(r);
        const int64_t k = int64_t(kt) * BK + krow;
        const int n = nb * BN + nc * CH;
        Elem v[CH];
        if (k < K && n < p.ocg) {
            const int tap = int(k / p.icg);
            const int ic = int(k - int64_t(tap) * p.icg);
            const int kd = tap / (p.kh * p.kw);
            const int rh = tap - kd * p.kh * p.kw;
            const int kh = rh / p.kw;
            const int kw = rh - kh * p.kw;
            const int64_t so = int64_t(g) * p.w_group + int64_t(ic) * p.w_ic +
                               int64_t(kd) * p.w_kd + int64_t(kh) * p.w_kh +
                               int64_t(kw) * p.w_kw + int64_t(n) * p.w_oc;
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                v[c] = (n + c < p.ocg) ? src[so + int64_t(c) * p.w_oc] : Elem(0);
            }
        } else {
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                v[c] = Elem(0);
            }
        }
        Elem* out = dst + ((int64_t(g) * k_tiles + kt) * nblk + nb) * (int64_t(BK) * BN) +
                    f16_swz_n<S>(krow, nc * CH);
        *reinterpret_cast<uint4*>(out) = *reinterpret_cast<const uint4*>(v);
    }
}

/// Elements in the prepacked panel blob for a tile shape.
template <class S>
inline int64_t c3_weight_panel_elems(const C3Params& p)
{
    const int64_t K = int64_t(p.icg) * p.kd * p.kh * p.kw;
    const int64_t k_tiles = (K + S::BK - 1) / S::BK;
    const int64_t nblk = (p.ocg + S::BN - 1) / S::BN;
    return int64_t(p.groups) * k_tiles * nblk * S::BK * S::BN;
}

template <class S, class Elem>
inline void c3_pack_weight_panel(const C3Params& p, Elem* dst, cudaStream_t stream)
{
    constexpr int CH = 16 / int(sizeof(Elem));
    constexpr int kCols = S::BN / CH;
    const int64_t K = int64_t(p.icg) * p.kd * p.kh * p.kw;
    const int k_tiles = int((K + S::BK - 1) / S::BK);
    const int nblk = (p.ocg + S::BN - 1) / S::BN;
    const int64_t total = int64_t(p.groups) * k_tiles * nblk * int64_t(S::BK) * kCols;
    const int threads = 256;
    const int64_t nb = (total + threads - 1) / threads;
    const unsigned blocks = static_cast<unsigned>(nb > 4096 ? 4096 : nb);
    c3_pack_weight_panel_kernel<S, Elem><<<blocks, threads, 0, stream>>>(p, dst);
}

/// Allocate and fill the panel blob for the chosen 16-bit tile. Returns the
/// workspace (stream-ordered); `q` carries the panel pointer when `ws.ptr` is
/// non-null.
template <class Elem>
inline detail::GemmWorkspace c3_pack_for_tile(const C3Params& p, int tile, C3Params& q,
                                              cudaStream_t stream)
{
    const int64_t elems = tile == 1 ? c3_weight_panel_elems<C3ShapeHW>(p)
                            : tile == 2 ? c3_weight_panel_elems<C3ShapeHBD>(p)
                                        : c3_weight_panel_elems<C3ShapeH>(p);
    detail::GemmWorkspace ws =
        detail::gemm_workspace_alloc(elems * int64_t(sizeof(Elem)), stream);
    if (ws.ptr != nullptr) {
        if (tile == 1) {
            c3_pack_weight_panel<C3ShapeHW, Elem>(p, static_cast<Elem*>(ws.ptr), stream);
        } else if (tile == 2) {
            c3_pack_weight_panel<C3ShapeHBD, Elem>(p, static_cast<Elem*>(ws.ptr), stream);
        } else {
            c3_pack_weight_panel<C3ShapeH, Elem>(p, static_cast<Elem*>(ws.ptr), stream);
        }
        q = p;
        q.w_panel = ws.ptr;
    }
    return ws;
}

/// The f32 kernel: the SIMT tile over a padded panel ring.
template <class S, bool TRANS>
__global__ __launch_bounds__(S::threads, S::MinBlocks)
void conv3d_kernel_f(C3Params p)
{
    constexpr int BM = S::BM, BN = S::BN, BK = S::BK, ST = S::stages;

    extern __shared__ __align__(16) unsigned char c3_smem[];
    float* const sAbase = reinterpret_cast<float*>(c3_smem);
    float* const sBbase = sAbase + ST * S::a_panel(false);
    __shared__ C3RowTable<BM, TRANS> rows;
    __shared__ C3TapTab<TRANS> tab;

    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int warp_m = warp % S::wm;
    const int warp_n = warp / S::wm;

    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int n0 = static_cast<int>(blockIdx.y) * BN;
    const int64_t g = int64_t(blockIdx.z) % p.groups;
    const int64_t b = int64_t(blockIdx.z) / p.groups;

    const float* in = static_cast<const float*>(p.in) + b * p.in_batch + g * p.icg * p.in_c;
    const float* W = static_cast<const float*>(p.w) + g * p.w_group;
    float* out = static_cast<float*>(p.out) + b * p.out_batch + g * p.ocg * p.out_c;
    const float* bias =
        p.bias != nullptr ? static_cast<const float*>(p.bias) + g * p.ocg : nullptr;

    c3_row_table<TRANS, BM>(rows, p, m0, tid);
    c3_tap_table<TRANS>(tab, p, tid);
    C3Walk walk;
    c3_walk_init(p, c3_fill_k_offset<float, BK>(p, tid), BK, walk);
    C3Walk walkb[c3_b_walks<float, BK, BN, S::threads>()];
    c3_walk_b_init<float, BK, BN, S::threads>(p, walkb, tid);
    __syncthreads();

    bool tile_interior = false;
    if constexpr (!TRANS) {
        constexpr int CH = 16 / int(sizeof(float));
        constexpr int kRowsPerPass = S::threads / (BK / CH);
        const int dmax = (p.kd - 1) * p.dd, hmax = (p.kh - 1) * p.dh, wmax = (p.kw - 1) * p.dw;
        bool mine = p.fill_vec != 0;
        for (int row = tid / (BK / CH); mine && row < BM; row += kRowsPerPass) {
            mine = !rows.past[row] && rows.a[row] >= 0 && rows.a[row] + dmax < p.id &&
                   rows.b[row] >= 0 && rows.b[row] + hmax < p.ih && rows.c[row] >= 0 &&
                   rows.c[row] + wmax < p.iw;
        }
        tile_interior = __syncthreads_or(int(!mine)) == 0;
    }

    const int64_t K = int64_t(p.icg) * p.kd * p.kh * p.kw;
    const int kt_end = static_cast<int>((K + BK - 1) / BK);

    auto fill = [&](int kt, int stage) {
        const int64_t k0 = int64_t(kt) * BK;
        if (tile_interior) {
            if (K % BK == 0) {
                walk = c3_fill_a<float, BK, BM, S::threads, TRANS, true, true>(
                    p, C3PanelF<S::LDA>{sAbase + stage * S::a_panel(false)}, rows, tab, walk, k0,
                    in, tid, K);
            } else {
                walk = c3_fill_a<float, BK, BM, S::threads, TRANS, true, false>(
                    p, C3PanelF<S::LDA>{sAbase + stage * S::a_panel(false)}, rows, tab, walk, k0,
                    in, tid, K);
            }
        } else {
            walk = c3_fill_a<float, BK, BM, S::threads, TRANS, false, false>(
                p, C3PanelF<S::LDA>{sAbase + stage * S::a_panel(false)}, rows, tab, walk, k0, in,
                tid, K);
        }
        if (K % BK == 0) {
            c3_fill_b<float, BK, BN, S::threads, TRANS, true>(
                p, C3PanelF<S::LDN>{sBbase + stage * S::b_panel(false)}, n0, k0, W, tab, walkb,
                tid, K);
        } else {
            c3_fill_b<float, BK, BN, S::threads, TRANS, false>(
                p, C3PanelF<S::LDN>{sBbase + stage * S::b_panel(false)}, n0, k0, W, tab, walkb,
                tid, K);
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

    // Prime every stage but one; the loop keeps ST-1 groups in flight, so
    // `wait_group<ST-2>` retires exactly the tile about to be read.
#pragma unroll
    for (int t = 0; t < ST - 1; ++t) {
        fill(t, t % ST);
    }
    for (int kt = 0; kt < kt_end; ++kt) {
        const int stage = kt % ST;
        cp_async_wait_group<ST - 2>();
        __syncthreads();
        fill(kt + ST - 1, (kt + ST - 1) % ST);
        f32_gemm_tile<S, false, false>(sAbase + stage * S::a_panel(false),
                                       sBbase + stage * S::b_panel(false), warp_m, warp_n, lane,
                                       acc);
    }

    // A lane is four lane-rows by eight lane-cols: its accumulator row r is the
    // row eight apart, its column c the next column of the lane's row.
    const int lrow = lane % 8;
    const int lcol = lane / 8;
    const int row0 = warp_m * S::warpRows + lrow;
    const int col0 = warp_n * S::warpCols + lcol * S::LaneCol;
#pragma unroll
    for (int r = 0; r < S::LaneRow; ++r) {
        const int row = row0 + r * 8;
        const int m = m0 + row;
        if (m >= p.m) {
            continue;
        }
        const int64_t base = c3_obase(p, m);
#pragma unroll
        for (int c = 0; c < S::LaneCol; ++c) {
            const int n = n0 + col0 + c;
            if (n >= p.ocg) {
                continue;
            }
            float v = acc[r][c];
            float* dst = out + base + int64_t(n) * p.out_c;
            if (bias != nullptr) {
                v += bias[n];
            }
            if (p.add_to && p.pre_act) {
                v += *dst;
            }
            v = gemm_apply_qdq(p.qdq, v);
            v = fminf(fmaxf(v, p.min_clip), p.max_clip);
            v = gemm_apply_activation(p.ep, p.ep_alpha, p.ep_beta, v);
            v = epi_quant_apply(p, v, int64_t(g) * p.ocg + n);
            if (p.add_to && !p.pre_act) {
                v += *dst;
            }
            *dst = v;
        }
    }
}

/// The 16-bit tile's straight-line epilogue: the row offset and the channel
/// bounds once an output row, the bias already in registers, then clip and the
/// tagged activation. The generic chain stays the fallback for a residual, a
/// QDQ round trip or an epilogue quant stage.
template <class S, class Elem, int Epi, bool Fast>
__device__ inline void c3_store_plain_h(const C3Params& p, Elem* out, int64_t g,
                                        const float (&acc)[S::MA][S::NA][4],
                                        const float (&bv)[S::NA][2], int m0, int n0,
                                        int warp_m, int warp_n, int cm, int cn)
{
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int m = m0 + warp_m * S::WM + i * 16 + cm + rr * 8;
            if (m >= p.m) {
                continue;
            }
            const int64_t base = c3_obase(p, m);
#pragma unroll
            for (int j = 0; j < S::NA; ++j) {
                const int gn = n0 + warp_n * S::WN + j * 8 + cn;
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int n = gn + cc;
                    if (n >= p.ocg) {
                        continue;
                    }
                    float v = acc[i][j][rr * 2 + cc] + bv[j][cc];
                    v = conv_epi::plain_value<Epi, Fast>(v, p.min_clip, p.max_clip, p.ep,
                                                         p.ep_alpha, p.ep_beta);
                    s_store(out + base + int64_t(n) * p.out_c, v);
                }
            }
        }
    }
}

/// The 16-bit kernel: the m16n8k16 tile over a swizzled panel ring.
template <class S, class Elem, bool TRANS>
__global__ __launch_bounds__(S::threads, S::MinBlocks)
void conv3d_kernel_h(C3Params p)
{
    constexpr int BM = S::BM, BN = S::BN, BK = S::BK, ST = S::stages;
    /// f16 accumulates in the tensor core's f16 form; bf16 has only f32.
    constexpr bool Acc16 = std::is_same_v<Elem, __half>;

    extern __shared__ __align__(16) unsigned char c3_smem[];
    Elem* const sAbase = reinterpret_cast<Elem*>(c3_smem);
    Elem* const sBbase = sAbase + ST * S::kAMax;
    __shared__ C3RowTable<BM, TRANS> rows;
    __shared__ C3TapTab<TRANS> tab;

    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int warp_m = warp % S::wm;
    const int warp_n = warp / S::wm;

    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int n0 = static_cast<int>(blockIdx.y) * BN;
    const int64_t g = int64_t(blockIdx.z) % p.groups;
    const int64_t b = int64_t(blockIdx.z) / p.groups;

    const Elem* in = static_cast<const Elem*>(p.in) + b * p.in_batch + g * p.icg * p.in_c;
    const Elem* W = static_cast<const Elem*>(p.w) + g * p.w_group;
    Elem* out = static_cast<Elem*>(p.out) + b * p.out_batch + g * p.ocg * p.out_c;
    const Elem* bias = p.bias != nullptr ? static_cast<const Elem*>(p.bias) + g * p.ocg : nullptr;

    c3_row_table<TRANS, BM>(rows, p, m0, tid);
    c3_tap_table<TRANS>(tab, p, tid);
    C3Walk walk;
    c3_walk_init(p, c3_fill_k_offset<Elem, BK>(p, tid), BK, walk);
    C3Walk walkb[c3_b_walks<Elem, BK, BN, S::threads>()];
    if (p.w_panel == nullptr) {
        c3_walk_b_init<Elem, BK, BN, S::threads>(p, walkb, tid);
    }
    __syncthreads();

    // The block's padding verdict, once: every row this block gathers reads
    // inside the volume for all taps. Forward pose only -- the transposed pose's
    // residue test is per tap, not per row, so its fill keeps the walk.
    bool tile_interior = false;
    if constexpr (!TRANS) {
        constexpr int CH = 16 / int(sizeof(Elem));
        constexpr int kRowsPerPass = S::threads / (BK / CH);
        const int dmax = (p.kd - 1) * p.dd, hmax = (p.kh - 1) * p.dh, wmax = (p.kw - 1) * p.dw;
        bool mine = p.fill_vec != 0;
        for (int row = tid / (BK / CH); mine && row < BM; row += kRowsPerPass) {
            mine = !rows.past[row] && rows.a[row] >= 0 && rows.a[row] + dmax < p.id &&
                   rows.b[row] >= 0 && rows.b[row] + hmax < p.ih && rows.c[row] >= 0 &&
                   rows.c[row] + wmax < p.iw;
        }
        tile_interior = __syncthreads_or(int(!mine)) == 0;
    }

    const int64_t K = int64_t(p.icg) * p.kd * p.kh * p.kw;
    const int kt_end = static_cast<int>((K + BK - 1) / BK);

    auto fill = [&](int kt, int stage) {
        const int64_t k0 = int64_t(kt) * BK;
        if (tile_interior) {
            if (K % BK == 0) {
                walk = c3_fill_a<Elem, BK, BM, S::threads, TRANS, true, true>(
                    p, C3PanelA<S, Elem>{sAbase + stage * S::kAMax}, rows, tab, walk, k0, in, tid,
                    K);
            } else {
                walk = c3_fill_a<Elem, BK, BM, S::threads, TRANS, true, false>(
                    p, C3PanelA<S, Elem>{sAbase + stage * S::kAMax}, rows, tab, walk, k0, in, tid,
                    K);
            }
        } else {
            walk = c3_fill_a<Elem, BK, BM, S::threads, TRANS, false, false>(
                p, C3PanelA<S, Elem>{sAbase + stage * S::kAMax}, rows, tab, walk, k0, in, tid, K);
        }
        if (p.w_panel != nullptr) {
            // The prepacked panel is the shared panel verbatim: two 16 B copies
            // a thread, no tap decode. A pipeline overrun stage clamps to the
            // last real panel; the mainloop never reads it.
            const Elem* wpan = static_cast<const Elem*>(p.w_panel);
            const int k_tiles = int((K + BK - 1) / BK);
            const int nblk = (int(p.ocg) + BN - 1) / BN;
            int kt_p = int(k0 / BK);
            if (kt_p >= k_tiles) {
                kt_p = k_tiles - 1;
            }
            const Elem* src = wpan + ((int64_t(g) * k_tiles + kt_p) * nblk + int(blockIdx.y)) *
                                         (int64_t(BK) * BN);
            Elem* const sB = sBbase + stage * S::kBMax;
            constexpr int kChunks = BK * BN * int(sizeof(Elem)) / 16;
            static_assert(kChunks % S::threads == 0, "the panel copy must divide evenly");
            constexpr int kPer = kChunks / S::threads;
#pragma unroll
            for (int i = 0; i < kPer; ++i) {
                const int c = tid + i * S::threads;
                cp_async_ca_16B(reinterpret_cast<uint4*>(sB) + c,
                                reinterpret_cast<const uint4*>(src) + c);
            }
        } else if (K % BK == 0) {
            c3_fill_b<Elem, BK, BN, S::threads, TRANS, true>(
                p, C3PanelB<S, Elem>{sBbase + stage * S::kBMax}, n0, k0, W, tab, walkb, tid, K);
        } else {
            c3_fill_b<Elem, BK, BN, S::threads, TRANS, false>(
                p, C3PanelB<S, Elem>{sBbase + stage * S::kBMax}, n0, k0, W, tab, walkb, tid, K);
        }
        cp_async_commit_group();
    };

    // The f32 carry the f16 running sum folds into.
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

    // C: lane l holds (m = l/4, n = 2*(l%4)), plus the +1 column and the +8 row.
    const int cm = lane / 4;
    const int cn = 2 * (lane % 4);
    // The bias depends on the column pair alone: read it once per lane here
    // instead of once per output element.
    float bv[S::NA][2];
#pragma unroll
    for (int j = 0; j < S::NA; ++j) {
        const int gn = n0 + warp_n * S::WN + j * 8 + cn;
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            const int n = gn + cc;
            bv[j][cc] = (bias != nullptr && n < p.ocg) ? s_load(bias + n) : 0.0f;
        }
    }

    /// One lane's element: the bias, the residual, the clip and the epilogue.
    auto emit = [&](int i, int j, int rr, int cc, float v) {
        const int m = m0 + warp_m * S::WM + i * 16 + cm + rr * 8;
        const int n = n0 + warp_n * S::WN + j * 8 + cn + cc;
        if (m >= p.m || n >= p.ocg) {
            return;
        }
        const int64_t base = c3_obase(p, m);
        Elem* dst = out + base + int64_t(n) * p.out_c;
        if (bias != nullptr) {
            v += bv[j][cc];
        }
        if (p.add_to && p.pre_act) {
            v += s_load(dst);
        }
        v = gemm_apply_qdq(p.qdq, v);
        v = fminf(fmaxf(v, p.min_clip), p.max_clip);
        v = gemm_apply_activation(p.ep, p.ep_alpha, p.ep_beta, v);
        v = epi_quant_apply(p, v, int64_t(g) * p.ocg + n);
        if (p.add_to && !p.pre_act) {
            v += s_load(dst);
        }
        s_store(dst, v);
    };

#pragma unroll
    for (int t = 0; t < ST - 1; ++t) {
        fill(t, t % ST);
    }
    // The panels' ldmatrix addressing, resolved once (see `f16_lane_off`).
    const F16LaneOff<S, false, false> lane_off =
        f16_lane_off<S, false, false>(warp_m, warp_n, lane);
    const uint32_t sA_u32 = smem_addr_u32(sAbase);
    const uint32_t sB_u32 = smem_addr_u32(sBbase);
    for (int kt = 0; kt < kt_end; ++kt) {
        const int stage = kt % ST;
        cp_async_wait_group<ST - 2>();
        __syncthreads();
        fill(kt + ST - 1, (kt + ST - 1) % ST);
        const uint32_t sA_stage = sA_u32 + uint32_t(stage * 2 * S::kAMax);
        const uint32_t sB_stage = sB_u32 + uint32_t(stage * 2 * S::kBMax);
        if constexpr (Acc16) {
            f16_gemm_tile_acc16_u32<S, Elem, false, false>(sA_stage, sB_stage, lane_off.a,
                                                           lane_off.b, acc16);
            if ((kt + 1) % kFoldTiles == 0) {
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

    if (conv_epi::plain_of(p.add_to != 0, p.qdq, p.ep_quant)) {
        const int tag = conv_epi::tag_of(p.ep);
#define NNOPS_C3_STORE_H(E)                                                                    \
    c3_store_plain_h<S, Elem, E, true>(p, out, g, acc, bv, m0, n0, warp_m, warp_n, cm, cn)
        NNOPS_CONV_EPI_SWITCH(tag, NNOPS_C3_STORE_H);
#undef NNOPS_C3_STORE_H
        return;
    }
#pragma unroll
    for (int i = 0; i < S::MA; ++i) {
#pragma unroll
        for (int j = 0; j < S::NA; ++j) {
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    emit(i, j, rr, cc, acc[i][j][rr * 2 + cc]);
                }
            }
        }
    }
}

/// The transposed pose's depthwise route, in depthwise_transpose_conv3d.cu.
/// Returns false when the geometry is not one channel a group on both sides or
/// the grid does not fit it, and the caller keeps the GEMM.
bool transpose_conv3d_depthwise_cuda(const C3Params& p, int64_t batch, bool fp32,
                                     cudaStream_t stream);

/// The 16-bit tile a call takes: 0 the narrow 64x64, 1 the 64x128, 2 the
/// both-axes 128x128 -- the both-axes one when the group covers it and its grid
/// is deep enough, else the 64x128 one, else the 64x64. The pose matters: a
/// transposed gather at stride > 1 has no activation traffic to halve and takes
/// the 64x128 tile instead.
///
/// The wide tile's grid is half as deep as the narrow one's (64 voxels by 128
/// channels against 64x64), and a plane under ~1.5 waves pays more for that than
/// the reuse buys: 8x32x32x128 measured 0.83-0.88x against the narrow tile while
/// 12x32x32x128 read 1.06x and 32x32x32x128 1.13x. `ocg` alone would take the
/// wide tile on the first of those, where it is the slow one.
inline int c3_pick_tile16(const C3Params& p, int64_t batch, bool trans) noexcept
{
    if (!c3_wide16(p.ocg)) {
        return 0;
    }
    const int sms = nnops::backend::cuda::detail::device_sm_count();
    const int64_t sm = int64_t(sms > 0 ? sms : 38);
    const int64_t slices = batch * p.groups;
    const bool stride1 = p.sd == 1 && p.sh == 1 && p.sw == 1;
    // The both-axes tile halves the activation *and* the weight traffic: 1.09-1.24x
    // over the 64-voxel tile on every grid measured with at least ~a third of the
    // SMs in blocks of its own size (4 blocks read 0.53x, 16 read 1.19x). It wants
    // a full 128-channel group -- half its n is padding below that -- and the
    // transposed pose only takes it at stride 1: a transposed gather is mostly
    // rejected taps, so its m axis has no traffic to halve and the 64x128 tile wins
    // (1.18x at 4x16x16x128 s2 against its 0.96x).
    if (p.ocg >= C3ShapeHBD::BN && (!trans || stride1)) {
        const int64_t blocks = ceil_div(p.m, int64_t(C3ShapeHBD::BM)) *
                               ceil_div(int64_t(p.ocg), int64_t(C3ShapeHBD::BN)) * slices;
        if (blocks * 3 >= sm) {
            return 2;
        }
    }
    const int64_t blocks = ceil_div(p.m, int64_t(C3ShapeHW::BM)) *
                           ceil_div(int64_t(p.ocg), int64_t(C3ShapeHW::BN)) * slices;
    if (trans) {
        return blocks * 3 >= sm ? 1 : 0;
    }
    // The forward pose's 64x128 tile keeps the tighter rule the earlier sweep
    // tuned: it gives up half the grid's depth, so it wants 1.5 waves of its own
    // three-block residency.
    const int64_t wave = sm * C3ShapeHW::MinBlocks;
    return blocks * 2 >= wave * 3 ? 1 : 0;
}

template <class S, class Elem, bool TRANS>
inline Status c3_launch_h(const C3Params& p, dim3 grid, cudaStream_t stream)
{
    // The wide tile's panels plus its row table pass the 48 KB a block may take
    // without asking, so the opt-in runs once per instantiation.
    constexpr int smem = S::kSmemBytes;
    auto kernel = conv3d_kernel_h<S, Elem, TRANS>;
    static const cudaError_t cfg =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    (void)cfg;
    kernel<<<grid, S::threads, smem, stream>>>(p);
    return cuda_launch_status();
}

template <class Elem, bool TRANS>
inline Status c3_launch(const C3Params& p, dim3 grid, int tile, cudaStream_t stream)
{
    if constexpr (sizeof(Elem) == 4) {
        using S = C3Shape<Elem, TRANS>;
        constexpr int smem = S::panel_bytes(false, false);
        conv3d_kernel_f<S, TRANS><<<grid, S::threads, smem, stream>>>(p);
        return cuda_launch_status();
    } else if (tile == 1) {
        return c3_launch_h<C3ShapeHW, Elem, TRANS>(p, grid, stream);
    } else if (tile == 2) {
        return c3_launch_h<C3ShapeHBD, Elem, TRANS>(p, grid, stream);
    } else {
        return c3_launch_h<C3ShapeH, Elem, TRANS>(p, grid, stream);
    }
}

} // namespace nnops::backend::cuda::conv3d
