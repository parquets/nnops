/// @file depthwise_conv.cpp
/// @brief DepthwiseConv operator dispatch — descriptor checks and backend binding.
///
/// The weight is the HWCM [KH][KW][C] form (3D: [KD][KH][KW][C]) with a [C]
/// bias, whose every tap is a contiguous run of C channels — the pattern the
/// channel-lane kernel already reads a vector at a time, so there is no
/// prepack. The channel lane also covers the quantized s8/u8 pairs. Spatial
/// rank follows the input rank (4→2D, 5→3D).
///
/// Both backends fold a pre-activation residual into the sum before the
/// epilogue (the CUDA vector kernels read the destination into the sum, the
/// CPU does the same in its epilogue), so the order is honoured rather than
/// refused.

#include "nnops/ops/depthwise_conv.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

#include <cstdint>

namespace nnops {

NNOPS_DECLARE_CPU(DepthwiseConvAttributes, depthwise_conv_cpu)
NNOPS_DECLARE_CUDA(DepthwiseConvAttributes, depthwise_conv_cuda)

// ---- shape inference and validation ----------------------------------------

Status depthwise_conv_output_desc(const DepthwiseConvAttributes& attrs,
                                  const TensorDesc& input, const TensorDesc& weight,
                                  const TensorDesc& bias, TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, weight, bias};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    const std::vector<TensorDesc> outs =
        depthwise_conv_output_shape(attrs.kernel_size, attrs.stride, attrs.dilation,
                                    attrs.padding, 0 /* NOTSET */, inputs);
    if (outs.empty()) {
        return Status::invalid_argument;
    }
    out = outs[0];
    return Status::ok;
}

Status depthwise_conv_validate(const DepthwiseConvAttributes& attrs, const TensorDesc& input,
                               const TensorDesc& weight, const TensorDesc& bias,
                               const TensorDesc& out)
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
    const auto& in = inputs[0];
    // The channel lane loads a tap's channels as one vector, so the weight must
    // be the per-tap HWCM order.
    if (!is_channel_last(in.layout) || inputs[1].layout != TensorLayout::HWCM) {
        return Status::unsupported;
    }
    // f32/f16/s8/u8, plus bf16 where the build carries it — the per-backend
    // bf16 gate is check_views(), which runs before this in depthwise_conv().
    const DataType dt = in.dtype;
    if (dt != DataType::f32 && dt != DataType::f16 && dt != DataType::bf16 &&
        dt != DataType::s8 && dt != DataType::u8) {
        return Status::unsupported;
    }
    // A rank-4 call has one depth plane, so the D axis must be the no-op: a
    // KD of more than one (or a D pad) makes the kernel's tap lookup miss the
    // plane and silently keep the bias alone, while the reference just ignores
    // the entries. Refused here rather than computed as two different answers.
    if (static_cast<int64_t>(in.rank) == 4 &&
        (attrs.kernel_size[0] != 1 || attrs.padding[0] != 0)) {
        return Status::invalid_argument;
    }
    return Status::ok;
}

// ---- execution -------------------------------------------------------------

Status depthwise_conv(const DepthwiseConvAttributes& attrs, TensorView& out,
                      TensorView input, TensorView weight, TensorView bias,
                      const ComputeContext& ctx)
{
    const TensorView ins[] = {input, weight, bias};
    const size_t n = bias.is_empty() ? 2u : 3u;
    TensorView outs[] = {out};
    NNOPS_TRY(detail::check_views(ctx.backend, std::span<TensorView>(outs, 1),
                                  std::span<const TensorView>(ins, n), 2, 3, 1));

    NNOPS_TRY(depthwise_conv_validate(attrs, input.desc(), weight.desc(), bias.desc(),
                                      out.desc()));

    // Both backends fold a pre-activation residual before the epilogue (the
    // CUDA vector kernels read the destination into the sum, the CPU does the
    // same in its epilogue), so the order is honoured rather than refused. It
    // used to be gated here with the note that CUDA added it after; the kernel
    // learned the pre-activation form with Conv2D's depthwise route and this
    // gate outlived it.

    const std::span<const TensorView> view_in(ins, n);
    if (ctx.backend == Backend::CPU) {
        return backend::cpu::depthwise_conv_cpu(attrs, out, view_in, ctx);
    }
#if defined(NNOPS_HAS_CUDA)
    if (ctx.backend == Backend::CUDA) {
        return backend::cuda::depthwise_conv_cuda(attrs, out, view_in, ctx);
    }
#endif
    return Status::unsupported;
}

} // namespace nnops
