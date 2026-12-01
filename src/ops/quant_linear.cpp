/// @file quant_linear.cpp
/// @brief QuantizeLinear / DequantizeLinear operator dispatch.

#include "nnops/ops/quant_linear.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

namespace nnops {

namespace backend::cpu {
Status quantize_linear_cpu(const QuantLinearAttributes& attrs, TensorView& output,
                           std::span<const TensorView> inputs, const ComputeContext& ctx);
Status dequantize_linear_cpu(const QuantLinearAttributes& attrs, TensorView& output,
                             std::span<const TensorView> inputs, const ComputeContext& ctx);
} // namespace backend::cpu

#ifdef NNOPS_HAS_CUDA
namespace backend::cuda {
Status quantize_linear_cuda(const QuantLinearAttributes& attrs, TensorView& output,
                            std::span<const TensorView> inputs, const ComputeContext& ctx);
Status dequantize_linear_cuda(const QuantLinearAttributes& attrs, TensorView& output,
                              std::span<const TensorView> inputs, const ComputeContext& ctx);
} // namespace backend::cuda
#endif

namespace {

/// The two directions share a shape: a float side, an s8/u8 side, an f32 scale
/// and an s8/u8 zero point. The kernel reads the scale as f32 and the zero point
/// through its own storage tag, so a mismatch misreads the bytes.
Status check_quant_linear_dtypes(std::span<const TensorDesc> inputs,
                                 std::span<const TensorDesc> outputs, bool quantize)
{
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 3, 3, 1));
    const DataType flt = quantize ? inputs[0].dtype : outputs[0].dtype;
    const DataType qnt = quantize ? outputs[0].dtype : inputs[0].dtype;
    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(flt)) {
        return Status::unsupported;
    }
    if (qnt != DataType::s8 && qnt != DataType::u8) {
        return Status::invalid_argument;
    }
    if (inputs[1].dtype != DataType::f32) {
        return Status::invalid_argument;
    }
    if (inputs[2].dtype != DataType::s8 && inputs[2].dtype != DataType::u8) {
        return Status::invalid_argument;
    }
    // The arch kernels walk flat rows with a single stride.
    if (!detail::desc_rows_compact(inputs[0]) || !detail::desc_rows_compact(outputs[0])) {
        return Status::unsupported;
    }
    return Status::ok;
}

/// The shared attribute default is s8 (QuantizeLinear's output); a dequantize
/// output is always float, so an integer request means f32.
QuantLinearAttributes dequantize_attrs(const QuantLinearAttributes& attrs)
{
    QuantLinearAttributes a = attrs;
    if (a.output_dtype != DataType::f32 && a.output_dtype != DataType::f16) {
        a.output_dtype = DataType::f32;
    }
    return a;
}

} // namespace

Status quantize_linear_output_desc(const QuantLinearAttributes& attrs,
                                   const TensorDesc& input, const TensorDesc& scale,
                                   const TensorDesc& zero_point, TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, scale, zero_point};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    out = quantize_linear_output_shape(inputs, attrs.output_dtype)[0];
    return Status::ok;
}

Status quantize_linear_validate(const QuantLinearAttributes& attrs, const TensorDesc& input,
                                const TensorDesc& scale, const TensorDesc& zero_point,
                                const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, scale, zero_point};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    return check_quant_linear_dtypes(inputs, outputs, true);
}

Status quantize_linear(const QuantLinearAttributes& attrs, TensorView& out, TensorView input,
                       TensorView scale, TensorView zero_point, const ComputeContext& ctx)
{
    const TensorView ins[] = {input, scale, zero_point};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 3, 3, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return quantize_linear_validate(attrs, i[0], i[1], i.size() > 2 ? i[2] : TensorDesc{}, o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::quantize_linear_cpu(attrs, out, ins, ctx);
#ifdef NNOPS_HAS_CUDA
    case Backend::CUDA:
        return backend::cuda::quantize_linear_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

Status dequantize_linear_output_desc(const QuantLinearAttributes& attrs,
                                     const TensorDesc& input, const TensorDesc& scale,
                                     const TensorDesc& zero_point, TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, scale, zero_point};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    if (inputs.empty()) {
        return Status::invalid_argument;
    }
    out = dequantize_linear_output_shape(inputs, dequantize_attrs(attrs).output_dtype)[0];
    return Status::ok;
}

Status dequantize_linear_validate(const QuantLinearAttributes& attrs, const TensorDesc& input,
                                  const TensorDesc& scale, const TensorDesc& zero_point,
                                  const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, scale, zero_point};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    return check_quant_linear_dtypes(inputs, outputs, false);
}

Status dequantize_linear(const QuantLinearAttributes& attrs_in, TensorView& out, TensorView input,
                         TensorView scale, TensorView zero_point, const ComputeContext& ctx)
{
    // The kernel reads attrs.output_dtype; normalize it the way the descriptor
    // query does so the two cannot disagree.
    const QuantLinearAttributes attrs = dequantize_attrs(attrs_in);
    const TensorView ins[] = {input, scale, zero_point};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<4>(
        ctx.backend, outs, ins, 3, 3, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return dequantize_linear_validate(attrs, i[0], i[1], i.size() > 2 ? i[2] : TensorDesc{}, o[0]);
        }));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::dequantize_linear_cpu(attrs, out, ins, ctx);
#ifdef NNOPS_HAS_CUDA
    case Backend::CUDA:
        return backend::cuda::dequantize_linear_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
