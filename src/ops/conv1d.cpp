/// @file conv1d.cpp
/// @brief Conv1D operator dispatch — descriptor checks and the kernel table.
///
/// The weight order pairs with the activation exactly as it does on Conv2D: an
/// NHWC activation takes HWIO [K, IC/G, OC]. Only the raw order is accepted — a
/// prepacked blob has no 1D form, since the weight already is the [OC][IC/G·K]
/// matrix the GEMM wants.
///
/// Everything else — the depthwise hand-off, the int8 route, the L-axis chunk
/// split — lives in the CPU entry (backend/cpu/conv/conv1d.cpp).

#include "nnops/ops/conv1d.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"
#include "nnops/detail/padding.hpp"

namespace nnops {

NNOPS_DECLARE_CPU(Conv1DAttributes, conv1d_cpu)
NNOPS_DECLARE_CUDA(Conv1DAttributes, conv1d_cuda)

// ---- shape inference and validation ----------------------------------------

Status conv1d_output_desc(const Conv1DAttributes& attrs, const TensorDesc& input,
                          const TensorDesc& weight, const TensorDesc& bias, TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, weight, bias};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    if (inputs.size() < 2) {
        return Status::invalid_argument;
    }
    // HWIO's last axis is OC, so the channel count is the weight's last dim.
    const bool wt_hwio = is_channel_last_weight(inputs[1].layout);
    std::vector<TensorDesc> outs =
        conv1d_output_shape(attrs.kernel_size, attrs.stride, attrs.dilation,
                            pad_begin(attrs, 0), pad_end(attrs, 0),
                            static_cast<int>(attrs.auto_pad), attrs.groups, inputs, wt_hwio);
    if (outs.empty()) {
        return Status::invalid_argument;
    }
    // The quantized route writes s8/u8 when output_dtype says so, else the fp
    // activation's dtype (output_dtype for a pre-quantized one).
    if (is_quantized_conv1d(inputs[1].dtype)) {
        const DataType act = inputs[0].dtype;
        const bool fp_act = (act == DataType::f32 || act == DataType::f16);
        const DataType odt = attrs.output_dtype;
        const bool int_out = odt == DataType::s8 || odt == DataType::u8;
        outs[0].dtype = (int_out || !fp_act) ? odt : act;
    }
    out = outs[0];
    return Status::ok;
}

Status conv1d_validate(const Conv1DAttributes& attrs, const TensorDesc& input,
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
    // Rank 3 exactly: the lift reads shape(1) as the signal ([N, L, C]) and
    // fabricates the height axis, so anything else would be silently
    // misdescribed.
    NNOPS_TRY(detail::check_rank(inputs[0].rank, 3, 3));
    NNOPS_TRY(detail::check_rank(outputs[0].rank, 3, 3));
    NNOPS_TRY(detail::check_rank(inputs[1].rank, 3, 3));

    // A raw HWIO weight only: the packed and Winograd forms describe a 2D kernel.
    NNOPS_TRY(detail::require(is_channel_last(inputs[0].layout) &&
                              is_channel_last_weight(inputs[1].layout)));

    // Same rule as Conv2D: a quantized weight's floating-point activation and
    // output are one type, since the route quantizes the activation per call
    // and requantizes into that same float.
    if (is_quantized_conv1d(inputs[1].dtype) && !outputs.empty()) {
        const DataType act = inputs[0].dtype;
        const DataType odt = outputs[0].dtype;
        const bool fp_act = act == DataType::f32 || act == DataType::f16;
        const bool fp_out = odt == DataType::f32 || odt == DataType::f16;
        if (fp_act && fp_out && odt != act) {
            return Status::unsupported;
        }
    }
    (void)attrs;
    return Status::ok;
}

// ---- execution -------------------------------------------------------------

Status conv1d(const Conv1DAttributes& attrs, TensorView& out, TensorView input,
              TensorView weight, TensorView bias, const ComputeContext& ctx)
{
    const TensorView ins[] = {input, weight, bias};
    const size_t n = bias.is_empty() ? 2u : 3u;
    TensorView outs[] = {out};
    NNOPS_TRY(detail::check_views(ctx.backend, std::span<TensorView>(outs, 1),
                                  std::span<const TensorView>(ins, n), 2, 3, 1));

    NNOPS_TRY(conv1d_validate(attrs, input.desc(), weight.desc(), bias.desc(), out.desc()));

    const std::span<const TensorView> view_in(ins, n);
    if (ctx.backend == Backend::CPU) {
        return backend::cpu::conv1d_cpu(attrs, out, view_in, ctx);
    }
#if defined(NNOPS_HAS_CUDA)
    if (ctx.backend == Backend::CUDA) {
        return backend::cuda::conv1d_cuda(attrs, out, view_in, ctx);
    }
#endif
    return Status::unsupported;
}

} // namespace nnops
