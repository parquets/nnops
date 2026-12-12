/// @file conv3d.cu
/// @brief CUDA Conv3D — the 3-D implicit GEMM of conv3d_common.cuh, posed as a
///        forward gather.
///
/// The activation is NDHWC and the weight DHWIO [KD][KH][KW][IC/G][OC], so the
/// reduction's k index (tap·IC/G + ic) is the weight's own innermost order and
/// its OC axis is contiguous. Both are walked through their strides anyway, so
/// a padded weight reads correctly.
///
/// What is refused: the quantized family (a prepacked DHWIO blob is the CPU's),
/// and any dtype the kernel has no instantiation for.

#include "conv3d_common.cuh"
#include "nnops/core/tensor_layout.hpp"
#include "nnops/ops/conv3d.hpp"
#include "nnops/detail/padding.hpp"

#include <climits>
#include <span>

namespace nnops::backend::cuda {
namespace {

using namespace conv3d;

template <class Elem>
Status conv3d_impl(const C3Params& p, dim3 grid, int tile, cudaStream_t stream)
{
    return c3_launch<Elem, false>(p, grid, tile, stream);
}

} // anonymous namespace

Status conv3d_cuda(const Conv3DAttributes& attrs, TensorView& output,
                   std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const TensorView& act = inputs[0];
    const TensorView& wgt = inputs[1];
    const TensorView* bias = inputs.size() > 2 ? &inputs[2] : nullptr;

    // The quantized family has no CUDA route, and the prepacked blob is the
    // CPU im2col route's — this kernel reads the raw weight's own strides.
    if (is_quantized_conv3d(wgt.data_type()) || is_packed_conv3d_weight(wgt.layout())) {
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

    if (dt == DataType::f32) {
        return conv3d_impl<float>(p, grid, tile, stream);
    }
    if (dt == DataType::f16) {
        return conv3d_impl<__half>(p, grid, tile, stream);
    }
    return conv3d_impl<__nv_bfloat16>(p, grid, tile, stream);
}

} // namespace nnops::backend::cuda
