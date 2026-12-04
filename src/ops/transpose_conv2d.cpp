/// @file transpose_conv2d.cpp
/// @brief TransposeConv2D operator dispatch — descriptor checks and the kernel
///        table.
///
/// Two routes, named by the caller. ColGemm is the universal pixel/col-GEMM
/// path. Depthwise is the groups == IC == OC geometry, whose weight is
/// [IC, OC/G, KH, KW] = [C, 1, KH, KW]; the depthwise kernels read that form in
/// place (the entry repacks it to the per-tap [KH][KW][C] order once per call).
/// A weight that does not belong to the named route is refused, never silently
/// rerouted.

#include "nnops/ops/transpose_conv2d.hpp"
#include "nnops/ops/depthwise_transpose_conv.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"
#include "nnops/detail/padding.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(TransposeConv2DAttributes, transpose_conv2d_cpu)
NNOPS_DECLARE_CPU(DepthwiseTransposeConv2DAttributes, depthwise_transpose_conv_cpu)
NNOPS_DECLARE_CUDA(TransposeConv2DAttributes, transpose_conv2d_cuda)
NNOPS_DECLARE_CUDA(DepthwiseTransposeConv2DAttributes, depthwise_transpose_conv_cuda)

namespace {

bool is_fp(DataType dtype) noexcept
{
    return dtype == DataType::f32 || dtype == DataType::f16 || dtype == DataType::bf16;
}

} // namespace

// ---- policy queries --------------------------------------------------------

bool depthwise_applicable(const TransposeConv2DAttributes& attrs, const TensorDesc& weight)
{
    if (attrs.groups <= 1 || weight.rank != 4) {
        return false;
    }
    return weight.dims[1] == 1 && weight.dims[0] == attrs.groups;
}

// ---- shape inference and validation ----------------------------------------

Status transpose_conv2d_output_desc(const TransposeConv2DAttributes& attrs,
                                    const TensorDesc& input, const TensorDesc& weight,
                                    const TensorDesc& bias, TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, weight, bias};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    if (inputs.size() < 2) {
        return Status::invalid_argument;
    }
    const std::array<int64_t, 2> pb = {pad_begin(attrs, 0), pad_begin(attrs, 1)};
    const std::array<int64_t, 2> pe = {pad_end(attrs, 0), pad_end(attrs, 1)};
    std::vector<TensorDesc> outs =
        transpose_conv2d_output_shape(attrs.kernel_size, attrs.stride, attrs.dilation, pb, pe,
                                      attrs.output_padding, attrs.groups, inputs);
    if (outs.empty()) {
        return Status::invalid_argument;
    }
    // The quantized route writes s8/u8 when output_dtype says so, else the fp
    // activation's dtype (output_dtype for a pre-quantized one); an unsupported
    // request passes through for the kernel to refuse.
    if (is_quantized_transpose_conv2d(inputs[1].dtype)) {
        const DataType act = inputs[0].dtype;
        const bool fp_act = (act == DataType::f32 || act == DataType::f16);
        const DataType odt = attrs.output_dtype;
        const bool int_out = odt == DataType::s8 || odt == DataType::u8;
        outs[0].dtype = (int_out || !fp_act) ? odt : act;
    }
    out = outs[0];
    return Status::ok;
}

Status transpose_conv2d_validate(const TransposeConv2DAttributes& attrs,
                                 const TensorDesc& input, const TensorDesc& weight,
                                 const TensorDesc& bias, const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, weight, bias};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    // input, weight [, bias]
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 2, 3, 1));
    // The transposed routes still walk a symmetric pad; an explicit asymmetric
    // one is refused until its reverse-direction geometry is implemented.
    NNOPS_TRY(detail::require(!has_explicit_padding(attrs), Status::unsupported));
    // The fp routes fold the residual in before the epilogue; the quantized
    // route refuses add_to outright, so it has no pre-activation order either.
    if (attrs.add_to && attrs.residual_pre_activation && inputs.size() > 1 &&
        is_quantized_transpose_conv2d(inputs[1].dtype)) {
        return Status::unsupported;
    }
    NNOPS_TRY(detail::require(is_channel_last(inputs[0].layout)));

    switch (attrs.algorithm) {
    case TransposeConv2DAlgorithm::Depthwise: {
        // The depthwise entry reads the [C, 1, KH, KW] weight the grouped op
        // carries; the quantized route stays on ColGemm.
        NNOPS_TRY(detail::require(depthwise_applicable(attrs, inputs[1])));
        NNOPS_TRY(detail::require(is_fp(inputs[0].dtype), Status::unsupported));
        NNOPS_TRY(detail::require(inputs[1].dtype == inputs[0].dtype, Status::unsupported));
        NNOPS_TRY(detail::require(outputs[0].dtype == inputs[0].dtype, Status::unsupported));
        break;
    }
    case TransposeConv2DAlgorithm::ColGemm:
        break;
    }
    return Status::ok;
}

// ---- execution -------------------------------------------------------------

Status transpose_conv2d(const TransposeConv2DAttributes& attrs, TensorView& out,
                        TensorView input, TensorView weight, TensorView bias,
                        const ComputeContext& ctx)
{
    const TensorView ins[] = {input, weight, bias};
    const size_t n = bias.is_empty() ? 2u : 3u;
    TensorView outs[] = {out};
    NNOPS_TRY(detail::check_views(ctx.backend, std::span<TensorView>(outs, 1),
                                  std::span<const TensorView>(ins, n), 2, 3, 1));

    NNOPS_TRY(transpose_conv2d_validate(attrs, input.desc(), weight.desc(), bias.desc(), out.desc()));

    const std::span<const TensorView> view_in(ins, n);
    switch (attrs.algorithm) {
    case TransposeConv2DAlgorithm::Depthwise: {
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
        if (ctx.backend == Backend::CPU) {
            return backend::cpu::depthwise_transpose_conv_cpu(dw, out, view_in, ctx);
        }
#if defined(NNOPS_HAS_CUDA)
        if (ctx.backend == Backend::CUDA) {
            return backend::cuda::depthwise_transpose_conv_cuda(dw, out, view_in, ctx);
        }
#endif
        return Status::unsupported;
    }
    case TransposeConv2DAlgorithm::ColGemm:
        if (ctx.backend == Backend::CPU) {
            return backend::cpu::transpose_conv2d_cpu(attrs, out, view_in, ctx);
        }
#if defined(NNOPS_HAS_CUDA)
        if (ctx.backend == Backend::CUDA) {
            return backend::cuda::transpose_conv2d_cuda(attrs, out, view_in, ctx);
        }
#endif
        return Status::unsupported;
    }
    return Status::unsupported;
}

} // namespace nnops
