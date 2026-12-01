/// @file transpose_conv3d.cpp
/// @brief TransposeConv3D operator dispatch — descriptor checks and backend
///        binding.
///
/// The weight is [IC, OC/G, KD, KH, KW] — input channel outermost, the
/// opposite of Conv3D's DHWIO — read in place. The floating-point route only:
/// there is no quantized 3-D transposed route.

#include "nnops/ops/transpose_conv3d.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(TransposeConv3DAttributes, transpose_conv3d_cpu)
NNOPS_DECLARE_CUDA(TransposeConv3DAttributes, transpose_conv3d_cuda)

// ---- shape inference and validation ----------------------------------------

Status transpose_conv3d_output_desc(const TransposeConv3DAttributes& attrs,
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
    const std::vector<TensorDesc> outs =
        transpose_conv3d_output_shape(attrs.kernel_size, attrs.stride, attrs.dilation,
                                      attrs.padding, attrs.output_padding, attrs.groups, inputs);
    if (outs.empty()) {
        return Status::invalid_argument;
    }
    out = outs[0];
    return Status::ok;
}

Status transpose_conv3d_validate(const TransposeConv3DAttributes& attrs,
                                 const TensorDesc& input, const TensorDesc& weight,
                                 const TensorDesc& bias, const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, weight, bias};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    (void)attrs;
    // input, weight [, bias]
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 2, 3, 1));
    const DataType dt = inputs[0].dtype;
    if (dt != DataType::f32 && dt != DataType::f16 && dt != DataType::bf16) {
        return Status::unsupported;
    }
    if (outputs[0].dtype != dt) {
        return Status::invalid_argument;
    }
    return detail::require(is_channel_last(inputs[0].layout));
}

// ---- execution -------------------------------------------------------------

Status transpose_conv3d(const TransposeConv3DAttributes& attrs, TensorView& out,
                        TensorView input, TensorView weight, TensorView bias,
                        const ComputeContext& ctx)
{
    const TensorView ins[] = {input, weight, bias};
    const size_t n = bias.is_empty() ? 2u : 3u;
    TensorView outs[] = {out};
    NNOPS_TRY(detail::check_views(ctx.backend, std::span<TensorView>(outs, 1),
                                  std::span<const TensorView>(ins, n), 2, 3, 1));

    NNOPS_TRY(transpose_conv3d_validate(attrs, input.desc(), weight.desc(), bias.desc(), out.desc()));

    const std::span<const TensorView> view_in(ins, n);
    if (ctx.backend == Backend::CPU) {
        return backend::cpu::transpose_conv3d_cpu(attrs, out, view_in, ctx);
    }
#if defined(NNOPS_HAS_CUDA)
    if (ctx.backend == Backend::CUDA) {
        return backend::cuda::transpose_conv3d_cuda(attrs, out, view_in, ctx);
    }
#endif
    return Status::unsupported;
}

} // namespace nnops
