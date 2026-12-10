/// @file transpose_conv3d.cu
/// @brief CUDA TransposeConv3D — the 3-D implicit GEMM of conv3d_common.cuh,
///        posed as the backward gather.
///
/// The output voxel o is written from the input voxels a scaled kernel names:
/// i = (o + pad − k·dil) / stride, and a tap that does not divide is not in that
/// output's reduction. The operator's own weight order is
/// [IC][OC/G][KD][KH][KW], so the kernel walks its five strides; the group
/// offset is on the IC axis, the opposite of Conv3D's.
///
/// The M axis is the output voxel, so a stride larger than one leaves the
/// reduction with fewer contributing taps rather than fewer output voxels —
/// that is what makes this the same kernel with a predicate.
///
/// **The weight's order is the one thing this pose pays that Conv3D does not.**
/// [IC][OC/G][KD][KH][KW] puts the tap axes innermost, so a panel row's output
/// channel run is a stride of KD·KH·KW elements: every B fill reads the weight
/// element by element, one 2-byte load a channel, and every block re-reads it.
/// One transposed copy into the workspace — the weight is at most a megabyte and
/// the panel gather is that many times over — turns the pose into Conv3D's
/// DHWIO order, whose 16 B copy path takes over.

#include "conv3d_common.cuh"
#include "../matmul/gemm_common.cuh" // the workspace the packed weight lives in
#include "nnops/ops/transpose_conv3d.hpp"

#include <algorithm>
#include <climits>
#include <span>

namespace nnops::backend::cuda {
namespace {

using namespace conv3d;

/// [IC][OC/G][KD][KH][KW] → DHWIO [KD][KH][KW][IC/G][OC/G] per group, the order
/// Conv3D's weight is in. One 16 B copy a thread along the output channels; the
/// reads walk the tap axes, which is the only order the source has. A row is
/// rounded up to the vector width, so a channel count that is not a multiple of
/// it still stores vectors — the tail is padding the fill never reads.
template <class Elem, int THREADS>
__global__ void tconv3d_weight_pack_kernel(const Elem* src, Elem* dst, C3Params p, int ocp)
{
    constexpr int CH = 16 / int(sizeof(Elem));
    using Vec = std::conditional_t<sizeof(Elem) == 2, uint4, float4>;
    const int taps = p.kd * p.kh * p.kw;
    const int nvo = ocp / CH;
    const int64_t total = int64_t(p.groups) * taps * p.icg * nvo;
    for (int64_t idx = int64_t(blockIdx.x) * THREADS + threadIdx.x; idx < total;
         idx += int64_t(gridDim.x) * THREADS) {
        int64_t r = idx;
        const int nv = static_cast<int>(r % nvo);
        r /= nvo;
        const int ic = static_cast<int>(r % p.icg);
        r /= p.icg;
        const int tap = static_cast<int>(r % taps);
        const int g = static_cast<int>(r / taps);

        const int kd = tap / (p.kh * p.kw);
        const int rh = tap - kd * p.kh * p.kw;
        const int kh = rh / p.kw;
        const int kw = rh - kh * p.kw;
        const int n = nv * CH;

        const int64_t so = int64_t(g) * p.w_group + int64_t(ic) * p.w_ic +
                           int64_t(n) * p.w_oc + int64_t(kd) * p.w_kd +
                           int64_t(kh) * p.w_kh + int64_t(kw) * p.w_kw;
        Elem* d = dst + ((int64_t(g) * taps + tap) * p.icg + ic) * ocp + n;
        if (n + CH <= p.ocg) {
            Vec v;
            Elem* e = reinterpret_cast<Elem*>(&v);
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                e[c] = src[so + int64_t(c) * p.w_oc];
            }
            *reinterpret_cast<Vec*>(d) = v;
        } else {
            for (int c = 0; n + c < p.ocg; ++c) {
                d[c] = src[so + int64_t(c) * p.w_oc];
            }
        }
    }
}

/// The packed row's width: the output channel count rounded up to one 16 B
/// vector. The copy and the fill both need a row that is a whole number of them.
template <class Elem>
constexpr int tconv3d_packed_row(int ocg)
{
    constexpr int CH = 16 / int(sizeof(Elem));
    return (ocg + CH - 1) / CH * CH;
}

template <class Elem>
void tconv3d_pack(const C3Params& p, Elem* dst, cudaStream_t stream)
{
    constexpr int kThreads = 256;
    constexpr int CH = 16 / int(sizeof(Elem));
    const int ocp = tconv3d_packed_row<Elem>(p.ocg);
    const int64_t total = int64_t(p.groups) * p.kd * p.kh * p.kw * p.icg * (ocp / CH);
    const unsigned blocks =
        static_cast<unsigned>(std::min<int64_t>((total + kThreads - 1) / kThreads, 4096));
    tconv3d_weight_pack_kernel<Elem, kThreads>
        <<<blocks, kThreads, 0, stream>>>(static_cast<const Elem*>(p.w), dst, p, ocp);
}

/// The packed weight's strides: Conv3D's DHWIO order, one group's taps blocked
/// together, the output channel run contiguous at `ocp` a row.
void tconv3d_packed_strides(C3Params& p, int ocp)
{
    p.w_oc = 1;
    p.w_ic = ocp;
    p.w_kw = int64_t(p.icg) * ocp;
    p.w_kh = p.w_kw * p.kw;
    p.w_kd = p.w_kh * p.kh;
    p.w_group = p.w_kd * p.kd;
}

template <class Elem>
Status tconv3d_impl(const C3Params& p, dim3 grid, int tile, cudaStream_t stream)
{
    return c3_launch<Elem, true>(p, grid, tile, stream);
}

} // anonymous namespace

Status transpose_conv3d_cuda(const TransposeConv3DAttributes& attrs, TensorView& output,
                             std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const TensorView& act = inputs[0];
    const TensorView& wgt = inputs[1];
    const TensorView* bias = inputs.size() > 2 ? &inputs[2] : nullptr;

    // The operator's own contract is f32/f16; the weight is
    // [IC][OC/G][KD][KH][KW].
    const DataType dt = act.data_type();
    if ((dt != DataType::f32 && dt != DataType::f16) || wgt.data_type() != dt ||
        output.data_type() != dt || wgt.rank() != 5) {
        return Status::unsupported;
    }
    if (output.numel() == 0) {
        return Status::ok;
    }

    C3Params p;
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
    p.pd = static_cast<int>(attrs.padding[0]);
    p.ph = static_cast<int>(attrs.padding[1]);
    p.pw = static_cast<int>(attrs.padding[2]);

    p.groups = static_cast<int>(attrs.groups);
    p.ocg = static_cast<int>(wgt.shape(1));
    p.icg = p.ic / p.groups;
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

    // [IC][OC/G][KD][KH][KW].
    p.w_ic = wgt.stride_elems(0);
    p.w_oc = wgt.stride_elems(1);
    p.w_kd = wgt.stride_elems(2);
    p.w_kh = wgt.stride_elems(3);
    p.w_kw = wgt.stride_elems(4);
    // A group steps along the weight's IC axis.
    p.w_group = p.icg * p.w_ic;
    // The packed weight is Conv3D's order, so the same k map applies.

    // 16 B copies: a tap's channel run is contiguous and aligned. The weight's
    // output channel run is a stride in this order and becomes contiguous in the
    // packed one, which is what the pack below is for.
    const int64_t ch = 16 / int64_t(data_type_size(dt));
    p.fill_vec = p.in_c == 1 && p.icg % ch == 0 && p.in_w % ch == 0 &&
                 p.in_batch % ch == 0 &&
                 reinterpret_cast<uintptr_t>(p.in) % 16 == 0;
    p.w_vec = 0;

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
    p.pre_act = (attrs.add_to && attrs.residual_pre_activation) ? 1 : 0;

    const int64_t k = int64_t(p.icg) * p.kd * p.kh * p.kw;
    if (p.icg <= 0 || p.ocg <= 0 || p.m <= 0 || k <= 0 || k > INT_MAX || p.groups <= 0 ||
        p.kd <= 0 || p.kh <= 0 || p.kw <= 0 || p.sd <= 0 || p.sh <= 0 || p.sw <= 0 ||
        p.dd <= 0 || p.dh <= 0 || p.dw <= 0) {
        return Status::unsupported;
    }
    if (int64_t(act.shape(0)) * p.groups > 65535) {
        return Status::unsupported;
    }
    // The gather's offsets are 32-bit: a slice whose span leaves the int range
    // would wrap, so it is refused rather than run.
    if (int64_t(p.id) * p.in_d > (int64_t(1) << 30) ||
        int64_t(p.ih) * p.in_h > (int64_t(1) << 30) ||
        int64_t(p.ic) * p.in_c > (int64_t(1) << 30) ||
        int64_t(p.od) * p.out_d > (int64_t(1) << 30) ||
        int64_t(p.oc) * p.out_c > (int64_t(1) << 30)) {
        return Status::unsupported;
    }

    const bool fp32 = dt == DataType::f32;

    // One input and one output channel a group has no channel axis to tile, so
    // the GEMM would run one live column of its 64 and the reduction would be the
    // tap list alone — 32 GFLOPS measured. That geometry is its own kernel, which
    // lanes the channel and walks the taps' stride classes; it declines with a
    // false, and everything else falls through to the GEMM below.
    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    if (transpose_conv3d_depthwise_cuda(p, int64_t(act.shape(0)), fp32, stream)) {
        return cudaGetLastError() == cudaSuccess ? Status::ok : Status::internal;
    }

    if (!c3_rows_fit<true>(p)) {
        return Status::unsupported;
    }

    const int tile = fp32 ? 0 : c3_pick_tile16(p, int64_t(act.shape(0)), true);
    const int64_t bm = fp32 ? int64_t(c3_bm<float, true>()) : int64_t(c3_bm16(tile));
    const int64_t bn = fp32 ? int64_t(c3_bn<float, true>()) : int64_t(c3_bn16(tile));
    const dim3 grid(static_cast<unsigned>(ceil_div(p.m, bm)),
                    static_cast<unsigned>(ceil_div(int64_t(p.ocg), bn)),
                    static_cast<unsigned>(int64_t(act.shape(0)) * p.groups));

    // The packed weight, transposed into Conv3D's order once a call. The copy is
    // the weight's own bytes against the panel gather's blocks times that, and
    // it is what makes the fill's 16 B path the one that runs.
    const int ocp = fp32 ? tconv3d_packed_row<float>(p.ocg)
                         : tconv3d_packed_row<__half>(p.ocg);
    detail::GemmWorkspace fws = detail::gemm_workspace_alloc(
        int64_t(p.groups) * k * ocp * int64_t(data_type_size(dt)), stream);
    if (fws.ptr != nullptr) {
        if (fp32) {
            tconv3d_pack<float>(p, static_cast<float*>(fws.ptr), stream);
        } else {
            tconv3d_pack<__half>(p, static_cast<__half*>(fws.ptr), stream);
        }
        p.w = fws.ptr;
        tconv3d_packed_strides(p, ocp);
        p.w_vec = reinterpret_cast<uintptr_t>(p.w) % 16 == 0;
    }

    const Status st = dt == DataType::f32 ? tconv3d_impl<float>(p, grid, tile, stream)
                                         : tconv3d_impl<__half>(p, grid, tile, stream);
    if (fws.ptr != nullptr) {
        detail::gemm_workspace_free(fws, stream);
    }
    return st;
}

} // namespace nnops::backend::cuda
