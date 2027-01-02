/// @file conv3d.cpp
/// @brief Conv3D operator dispatch — descriptor checks, kernel selection and the
///        packed weight.
///
/// The weight is DHWIO [KD][KH][KW][IC/G][OC] — TensorFlow's conv3d weight — or
/// the blob conv3d_prepack_weight() packed it into (PackedDHWIO, PackedDHWIOSme on an
/// SME machine). A packed blob is addressed as the GEMM's B and nothing else, so
/// it is refused by every shape it was not packed for.
///
/// Routes are explicit. ImplicitGemm is the grouped im2col + GEMM path and
/// handles any geometry, with a raw or packed weight. Depthwise is the
/// groups == OC with IC/G == 1 case: the channel-lane kernel reads the raw
/// weight as [KD][KH][KW][C] — the DHWIO order with the singleton axis dropped
/// — so the hand-over converts nothing. A weight that does not belong to the
/// named route is refused by conv3d_validate(), never silently rerouted.

#include "nnops/ops/conv3d.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"
#include "nnops/detail/padding.hpp"
#include "nnops/ops/depthwise_conv.hpp"
#include "backend/cpu/conv/conv3d_implicit_gemm_internal.h"

#include <span>
#include <vector>

namespace nnops {

namespace {

bool is_fp(DataType dtype) noexcept
{
    return dtype == DataType::f32 || dtype == DataType::f16 || dtype == DataType::bf16;
}

/// The depthwise kernels walk the weight as a dense [KD][KH][KW][C] run, so a
/// padded row is the one thing the hand-over cannot carry: it would read the pad
/// as channels. A pitched weight stays on the grouped route.
bool dense_weight_run(const TensorDesc& w) noexcept
{
    if (w.row_stride_elems == 0) {
        return true;  // unknown pitch means compact
    }
    const int64_t cols = w.dims[static_cast<size_t>(w.rank - 1)];
    const int64_t unit = static_cast<int64_t>(data_type_stride_unit(w.dtype));
    return w.row_stride_elems * unit == static_cast<int64_t>(data_type_row_bytes(w.dtype, cols));
}

} // anonymous namespace

NNOPS_DECLARE_CPU(Conv3DAttributes, conv3d_cpu)
NNOPS_DECLARE_CUDA(Conv3DAttributes, conv3d_cuda)
// The depthwise hand-off the Depthwise route takes.
NNOPS_DECLARE_CPU(DepthwiseConvAttributes, depthwise_conv_cpu)
NNOPS_DECLARE_CUDA(DepthwiseConvAttributes, depthwise_conv_cuda)

// ---- policy queries --------------------------------------------------------

bool depthwise_applicable(const Conv3DAttributes& attrs, const TensorDesc& weight)
{
    if (attrs.groups <= 1 || !is_channel_last_weight_3d(weight.layout) || weight.rank != 5) {
        return false;
    }
    return weight.dims[3] == 1 && weight.dims[4] == attrs.groups;
}

// ---- shape inference and validation ----------------------------------------

Status conv3d_output_desc(const Conv3DAttributes& attrs, const TensorDesc& input,
                          const TensorDesc& weight, const TensorDesc& bias, TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, weight, bias};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    if (inputs.size() < 2) {
        return Status::invalid_argument;
    }
    // A raw weight is DHWIO, so OC is its last axis; a packed blob leads with
    // OC. Anything else is malformed and is caught by validate().
    const bool raw = inputs[1].rank == 5 && is_channel_last_weight_3d(inputs[1].layout);
    const std::array<int64_t, 3> pb = {pad_begin(attrs, 0), pad_begin(attrs, 1),
                                       pad_begin(attrs, 2)};
    const std::array<int64_t, 3> pe = {pad_end(attrs, 0), pad_end(attrs, 1),
                                       pad_end(attrs, 2)};
    std::vector<TensorDesc> outs =
        conv3d_output_shape(attrs.kernel_size, attrs.stride, attrs.dilation, pb, pe,
                            static_cast<int>(attrs.auto_pad), attrs.groups, inputs, raw);
    if (outs.empty()) {
        return Status::invalid_argument;
    }
    // The quantized route writes s8/u8 when output_dtype says so, else the fp
    // activation's dtype (output_dtype for a pre-quantized one); an unsupported
    // request passes through for the kernel to refuse.
    if (is_quantized_conv3d(inputs[1].dtype)) {
        const DataType act = inputs[0].dtype;
        const bool fp_act = (act == DataType::f32 || act == DataType::f16);
        const DataType odt = attrs.output_dtype;
        const bool int_out = odt == DataType::s8 || odt == DataType::u8;
        outs[0].dtype = (int_out || !fp_act) ? odt : act;
    }
    out = outs[0];
    return Status::ok;
}

Status conv3d_validate(const Conv3DAttributes& attrs, const TensorDesc& input,
                       const TensorDesc& weight, const TensorDesc& bias,
                       const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, weight, bias};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    // input, weight [, bias]
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 2, 3, 1));
    NNOPS_TRY(
        detail::require(is_layout_supported(inputs[0].layout, LayoutSupport::ChannelLastOnly)));
    NNOPS_TRY(detail::require(inputs[0].rank == 5));

    const auto& wt = inputs[1];
    switch (attrs.algorithm) {
    case Conv3DAlgorithm::Depthwise:
        // The channel-lane kernel reads the raw DHWIO weight in place; a packed
        // blob has no depthwise reading and is refused.
        NNOPS_TRY(detail::require(is_channel_last_weight_3d(wt.layout) && wt.rank == 5));
        NNOPS_TRY(detail::require(depthwise_applicable(attrs, wt)));
        NNOPS_TRY(detail::require(wt.dims[3] * attrs.groups == inputs[0].dims[4]));
        NNOPS_TRY(detail::require(dense_weight_run(wt)));
        NNOPS_TRY(detail::require(is_fp(inputs[0].dtype) && is_fp(wt.dtype) &&
                                  is_fp(outputs[0].dtype)));
        NNOPS_TRY(detail::require(wt.dtype == inputs[0].dtype &&
                                  outputs[0].dtype == inputs[0].dtype));
        break;

    case Conv3DAlgorithm::ImplicitGemm:
        // A DHWIO weight (its channel counts must split into the attribute's
        // groups) or the packed form prepack produced.
        if (is_channel_last_weight_3d(wt.layout)) {
            NNOPS_TRY(detail::require(wt.rank == 5));
            NNOPS_TRY(detail::require(attrs.groups > 0));
            NNOPS_TRY(detail::require(wt.dims[3] * attrs.groups == inputs[0].dims[4]));
            NNOPS_TRY(detail::require(wt.dims[4] % attrs.groups == 0));
        } else {
            NNOPS_TRY(detail::require(is_packed_conv3d_weight(wt.layout) && wt.rank == 2));
        }
        break;
    }

    // A quantized weight quantizes its activation per call and requantizes into
    // the same float, so a floating-point activation and output are one type:
    // conv3d_output_desc reports the activation's dtype for such a call, and
    // this refuses the view that asks for the other one instead of converting
    // it silently.
    if (is_quantized_conv3d(inputs[1].dtype) && !outputs.empty()) {
        const DataType act = inputs[0].dtype;
        const DataType odt = outputs[0].dtype;
        const bool fp_act = act == DataType::f32 || act == DataType::f16;
        const bool fp_out = odt == DataType::f32 || odt == DataType::f16;
        if (fp_act && fp_out && odt != act) {
            return Status::unsupported;
        }
    }
    return Status::ok;
}

// ---- execution -------------------------------------------------------------

Status conv3d(const Conv3DAttributes& attrs_in, TensorView& out, TensorView input,
              TensorView weight, TensorView bias, const ComputeContext& ctx)
{
    const TensorView ins[] = {input, weight, bias};
    const size_t n = bias.is_empty() ? 2u : 3u;
    TensorView outs[] = {out};
    NNOPS_TRY(detail::check_views(ctx.backend, std::span<TensorView>(outs, 1),
                                  std::span<const TensorView>(ins, n), 2, 3, 1));

    NNOPS_TRY(conv3d_validate(attrs_in, input.desc(), weight.desc(), bias.desc(), out.desc()));

    // auto_pad lives in the descriptor; kernels only see explicit leading
    // padding.
    Conv3DAttributes attrs = attrs_in;
    if (attrs.auto_pad != Conv3DAttributes::AutoPad::NOTSET) {
        const int ap = static_cast<int>(attrs.auto_pad);
        for (int i = 0; i < 3; ++i) {
            attrs.padding[static_cast<size_t>(i)] = resolve_leading_padding(
                input.shape(1 + i), attrs.kernel_size[static_cast<size_t>(i)],
                attrs.stride[static_cast<size_t>(i)], attrs.dilation[static_cast<size_t>(i)],
                attrs.padding[static_cast<size_t>(i)], ap);
        }
        attrs.padding_begin = {0, 0, 0};
        attrs.padding_end = {0, 0, 0};
        attrs.auto_pad = Conv3DAttributes::AutoPad::NOTSET;
    }

    switch (attrs.algorithm) {
    case Conv3DAlgorithm::Depthwise: {
        DepthwiseConvAttributes dw;
        dw.kernel_size = attrs.kernel_size;
        dw.stride = attrs.stride;
        dw.dilation = attrs.dilation;
        // The depthwise window walk needs only the leading pad.
        dw.padding = {pad_begin(attrs, 0), pad_begin(attrs, 1), pad_begin(attrs, 2)};
        dw.epilogue = attrs.epilogue;
        dw.add_to = attrs.add_to;
        // The weight as [KD][KH][KW][C]: the innermost row is the channel run
        // in both orders, so the pitch and the layout are all that change.
        const int64_t wsh[4] = {weight.shape(0), weight.shape(1), weight.shape(2),
                                weight.shape(4)};
        const TensorView w_view(std::span<const int64_t>(wsh, 4), weight.data_type(),
                                const_cast<void*>(weight.ptr<void>()), weight.pitch(),
                                TensorLayout::HWCM);
        TensorView operands[3] = {input, w_view, bias};
        const std::span<const TensorView> view_in(operands, n);
        if (ctx.backend == Backend::CPU) {
            return backend::cpu::depthwise_conv_cpu(dw, out, view_in, ctx);
        }
#if defined(NNOPS_HAS_CUDA)
        if (ctx.backend == Backend::CUDA) {
            return backend::cuda::depthwise_conv_cuda(dw, out, view_in, ctx);
        }
#endif
        return Status::unsupported;
    }
    case Conv3DAlgorithm::ImplicitGemm: {
        const std::span<const TensorView> view_in(ins, n);
        if (ctx.backend == Backend::CPU) {
            return backend::cpu::conv3d_cpu(attrs, out, view_in, ctx);
        }
#if defined(NNOPS_HAS_CUDA)
        if (ctx.backend == Backend::CUDA) {
            return backend::cuda::conv3d_cuda(attrs, out, view_in, ctx);
        }
#endif
        return Status::unsupported;
    }
    }
    return Status::unsupported;
}

// ---- prepack ---------------------------------------------------------------

Status conv3d_prepack_weight_desc(const Conv3DAttributes& attrs, const TensorView& weight,
                           const ComputeContext& ctx, TensorDesc& out)
{
    if (weight.rank() != 5 || !is_channel_last_weight_3d(weight.layout())) {
        return Status::invalid_argument;
    }
    // Depthwise reads the raw weight in place; a GEMM blob would be useless and
    // slower.
    if (attrs.algorithm == Conv3DAlgorithm::Depthwise) {
        return Status::unsupported;
    }
    // Only the CPU im2col route has a packed weight.
    if (ctx.backend != Backend::CPU) {
        return Status::unsupported;
    }
    const TensorDesc d = backend::cpu::conv3d_packed_weight_desc(attrs, weight.desc());
    if (d.rank == 0) {
        return Status::unsupported;
    }
    out = d;
    return Status::ok;
}

Status conv3d_prepack_weight(const Conv3DAttributes& attrs, const TensorView& weight, TensorView& dst,
                      const ComputeContext& ctx)
{
    if (weight.rank() != 5 || !is_channel_last_weight_3d(weight.layout()) || dst.is_empty()) {
        return Status::invalid_argument;
    }
    if (attrs.algorithm == Conv3DAlgorithm::Depthwise) {
        return Status::unsupported;
    }
    if (ctx.backend != Backend::CPU) {
        return Status::unsupported;
    }
    const TensorDesc d = backend::cpu::conv3d_packed_weight_desc(attrs, weight.desc());
    if (d.rank == 0) {
        return Status::unsupported;
    }
    if (dst.layout() != d.layout || dst.rank() != d.rank || dst.shape(0) != d.dims[0] ||
        dst.shape(1) != d.dims[1]) {
        return Status::invalid_argument;
    }
    // The blob holds the panels only: compute() reads the scales back off the
    // destination view, so it must carry the source weight's QuantParams.
    if (is_quantized_conv3d(weight.data_type())) {
        const QuantParams& src = weight.quant_params();
        const QuantParams& qd = dst.quant_params();
        const bool carried = qd.granularity == src.granularity &&
                             qd.num_scales == src.num_scales && qd.scale == src.scale &&
                             qd.zero_point == src.zero_point &&
                             (src.scale_data == nullptr || qd.scale_data != nullptr) &&
                             (src.zero_point_data == nullptr || qd.zero_point_data != nullptr);
        if (!carried) {
            return Status::invalid_argument;
        }
    }
    backend::cpu::conv3d_packed_weight_pack(attrs, weight, dst, ctx);
    return Status::ok;
}

} // namespace nnops
