/// @file depthwise_transpose_conv.cpp
/// @brief DepthwiseTransposeConv2D operator dispatch — descriptor checks and
///        backend binding.
///
/// One weight per channel, read raw: the HWCM [KH][KW][C] form, whose every tap
/// is a contiguous run of C channels. There is no prepack — the storage order is
/// already the access pattern the kernel wants. A caller may also hand the
/// [C, 1, KH, KW] weight, because that is what a grouped TransposeConv2D passes
/// over when its group count meets its channel count; the entry repacks it to
/// the per-tap order.

#include "nnops/ops/depthwise_transpose_conv.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"
#include "nnops/detail/validate.hpp"

#include <cstdint>

namespace nnops {

NNOPS_DECLARE_CPU(DepthwiseTransposeConv2DAttributes, depthwise_transpose_conv_cpu)
NNOPS_DECLARE_CUDA(DepthwiseTransposeConv2DAttributes, depthwise_transpose_conv_cuda)

// ---- shape inference and validation ----------------------------------------

Status depthwise_transpose_conv2d_output_desc(const DepthwiseTransposeConv2DAttributes& attrs,
                                              const TensorDesc& input,
                                              const TensorDesc& weight_desc,
                                              const TensorDesc& bias_desc, TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, weight_desc, bias_desc};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    if (inputs.size() < 2) {
        return Status::invalid_argument;
    }
    std::vector<TensorDesc> outs =
        depthwise_transpose_conv_output_shape(attrs.kernel_size, attrs.stride, attrs.dilation,
                                              attrs.padding, attrs.output_padding, inputs);
    if (outs.empty()) {
        return Status::invalid_argument;
    }
    // The quantized route writes s8/u8 when output_dtype says so, else the fp
    // activation's dtype (output_dtype for a pre-quantized one); an unsupported
    // request passes through for the kernel to refuse.
    if (is_quantized_depthwise_transpose_conv2d(inputs[1].dtype)) {
        const DataType act = inputs[0].dtype;
        const bool fp_act = (act == DataType::f32 || act == DataType::f16);
        const DataType odt = attrs.output_dtype;
        const bool int_out = odt == DataType::s8 || odt == DataType::u8;
        outs[0].dtype = (int_out || !fp_act) ? odt : act;
    }
    out = outs[0];
    return Status::ok;
}

Status depthwise_transpose_conv2d_validate(const DepthwiseTransposeConv2DAttributes& attrs,
                                           const TensorDesc& input, const TensorDesc& weight_desc,
                                           const TensorDesc& bias_desc, const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, weight_desc, bias_desc};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    // input, weight [, bias]
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 2, 3, 1));
    const auto& in = inputs[0];
    const auto& weight = inputs[1];

    NNOPS_TRY(detail::require(in.rank == 4));

    if (is_quantized_depthwise_transpose_conv2d(weight.dtype)) {
        // The fp kernels fold the residual in before the epilogue; the integer
        // accumulate has no fold for it (add_to is refused below the same way).
        if (attrs.add_to && attrs.residual_pre_activation) {
            return Status::unsupported;
        }
        // s8 weights select the quantized route: the activation arrives fp and
        // is quantized inside, or already quantized; the bias is int32 on an
        // integer destination and the output dtype otherwise.
        const DataType adt = in.dtype;
        if (adt != DataType::f32 && adt != DataType::f16 && adt != DataType::bf16 &&
            adt != DataType::s8 && adt != DataType::u8) {
            return Status::unsupported;
        }
        if (inputs.size() > 2) {
            const DataType odt = outputs[0].dtype;
            const bool int_out = odt == DataType::s8 || odt == DataType::u8;
            NNOPS_TRY(detail::require(inputs[2].dtype == (int_out ? DataType::s32 : odt),
                                      Status::unsupported));
        }
    } else {
        if (in.dtype != DataType::f32 && in.dtype != DataType::f16 &&
            in.dtype != DataType::bf16) {
            return Status::unsupported;
        }
        NNOPS_TRY(detail::require(weight.dtype == in.dtype, Status::unsupported));
        if (inputs.size() > 2 && inputs[2].dtype != in.dtype) {
            return Status::unsupported;
        }
    }

    if (!is_channel_last(in.layout)) {
        return Status::unsupported;
    }
    // The channel lane loads a tap's channels as one vector. The per-tap
    // [KH][KW][C] weight gives it that directly; the transpose-conv
    // [C, 1, KH, KW] the routed grouped call carries has the channel axis
    // outermost, and the entry repacks it — the fp kernels only, since the
    // int8 route reads the per-channel scales off that weight in place.
    if (weight.layout == TensorLayout::HWCM && weight.rank == 3) {
        return detail::require(weight.dims[2] == in.dims[in.rank - 1]);
    }
    NNOPS_TRY(detail::require(!is_quantized_depthwise_transpose_conv2d(weight.dtype),
                              Status::unsupported));
    NNOPS_TRY(detail::require(weight.rank == 4, Status::unsupported));
    return detail::require(weight.dims[1] == 1 && weight.dims[0] == in.dims[in.rank - 1]);
}

// ---- execution -------------------------------------------------------------

Status depthwise_transpose_conv2d(const DepthwiseTransposeConv2DAttributes& attrs,
                                  TensorView& out, TensorView input, TensorView weight,
                                  TensorView bias, const ComputeContext& ctx)
{
    const TensorView ins[] = {input, weight, bias};
    const size_t n = bias.is_empty() ? 2u : 3u;
    TensorView outs[] = {out};
    NNOPS_TRY(detail::check_views(ctx.backend, std::span<TensorView>(outs, 1),
                                  std::span<const TensorView>(ins, n), 2, 3, 1));

    NNOPS_TRY(depthwise_transpose_conv2d_validate(attrs, input.desc(), weight.desc(),
                                                  bias.desc(), out.desc()));

    const std::span<const TensorView> view_in(ins, n);
    if (ctx.backend == Backend::CPU) {
        return backend::cpu::depthwise_transpose_conv_cpu(attrs, out, view_in, ctx);
    }
#if defined(NNOPS_HAS_CUDA)
    if (ctx.backend == Backend::CUDA) {
        return backend::cuda::depthwise_transpose_conv_cuda(attrs, out, view_in, ctx);
    }
#endif
    return Status::unsupported;
}

} // namespace nnops
