/// @file linear.cpp
/// @brief Linear operator dispatch — descriptor checks, the quantized output
///        dtype rule, and the packed-weight prepack.
///
/// Linear is MatMul with a transposed RHS: the weight is [N, K] and the product is
/// X × Wᵀ, so linear_prepack_weight() packs MatMul's transposed RHS at load
/// time (see MatMul for the float segment, Q4 decode and SME blobs). For an
/// integer GEMM (s8/u8 A against s8 B) the output dtype follows
/// output_dtype when it names a known type — f32/f16 dequantize, s32/s8/u8 stay
/// integral — defaulting to f32; the fp path keeps the input dtype the shape
/// helper already set.

#include "nnops/ops/linear.hpp"
#if defined(NNOPS_HAS_CUDA)
#include "backend/cuda/matmul/matmul_pack_cuda.h"
#endif
#include "nnops/ops/matmul.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"
#include "backend/cpu/matmul/matmul_helper.h"

#include <vector>

namespace nnops {

NNOPS_DECLARE_CPU(LinearAttributes, linear_cpu)
NNOPS_DECLARE_CUDA(LinearAttributes, linear_cuda)

Status linear_output_desc(const LinearAttributes& attrs, const TensorDesc& input,
                          const TensorDesc& weight, const TensorDesc& bias, TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, weight, bias};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    if (inputs.size() < 2 || inputs[0].rank < 1 || inputs[1].rank < 1) {
        return Status::invalid_argument;
    }
    std::vector<TensorDesc> shape = linear_output_shape(inputs);

    // The gated form's weight is [2N, K]: the output is the combined [..., N].
    if (attrs.gated && shape[0].rank >= 1 && inputs[1].rank == 2) {
        shape[0].dims[static_cast<size_t>(shape[0].rank - 1)] = inputs[1].dims[0] / 2;
    }

    if (is_int8_matmul(inputs[0].dtype, inputs[1].dtype)) {
        const DataType odt = attrs.output_dtype;
        const bool known = odt == DataType::f16 || odt == DataType::f32 || odt == DataType::s32 ||
                           odt == DataType::s8 || odt == DataType::u8;
        shape[0].dtype = known ? odt : DataType::f32;
    }

    out = shape[0];
    return Status::ok;
}

Status linear_validate(const LinearAttributes& attrs, const TensorDesc& input,
                       const TensorDesc& weight, const TensorDesc& bias,
                       const TensorDesc& out)
{
    const TensorDesc in_desc[] = {input, weight, bias};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 2, 3, 1));
    NNOPS_TRY(
        detail::require(is_layout_supported(inputs[0].layout, LayoutSupport::Any)));

    if (!attrs.gated) {
        return Status::ok;
    }

    // The gated combine implements Silu (SwiGLU), Gelu (GeGLU) and the plain
    // activations; anything else has no kernel.
    switch (attrs.gate_activation) {
    case EpilogueActivateType::Silu:
    case EpilogueActivateType::Gelu:
    case EpilogueActivateType::Relu:
    case EpilogueActivateType::Sigmoid:
    case EpilogueActivateType::Tanh:
    case EpilogueActivateType::None:
        break;
    default:
        return Status::unsupported;
    }

    const TensorDesc& x = inputs[0];
    const TensorDesc& w = inputs[1];
    const bool block_w = (w.dtype == DataType::q4_0 || w.dtype == DataType::q4_1) &&
                         x.dtype == DataType::f16;
    if (!detail::dtype_admitted<DataType::f32, DataType::f16>(x.dtype) ||
        (!block_w && w.dtype != x.dtype)) {
        return Status::unsupported;
    }
    if (w.rank != 2 || w.dims[0] <= 0 || (w.dims[0] % 2) != 0) {
        return Status::invalid_argument;
    }
    const int64_t n = w.dims[0] / 2;
    if (inputs.size() > 2) {
        const TensorDesc& b = inputs[2];
        if (b.dtype != x.dtype || b.numel() != w.dims[0]) {
            return Status::invalid_argument;
        }
    }
    if (outputs.size() == 1 && outputs[0].rank >= 1 &&
        outputs[0].dims[static_cast<size_t>(outputs[0].rank - 1)] != n) {
        return Status::invalid_argument;
    }
    return Status::ok;
}

Status linear(const LinearAttributes& attrs, TensorView& out, TensorView input,
              TensorView weight, TensorView bias, const ComputeContext& ctx)
{
    const TensorView ins[] = {input, weight, bias};
    const size_t n = bias.is_empty() ? 2u : 3u;
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<3>(
        ctx.backend, outs, std::span<const TensorView>(ins, n), 2, 3, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return linear_validate(attrs, i[0], i[1], i.size() > 2 ? i[2] : TensorDesc{}, o[0]);
        }));

    // Backend capabilities that are not descriptor rules.
    //
    // The CPU routes implement the pre-activation residual — int8 included —
    // but the gated combine and the CUDA kernel apply the residual after their
    // own activation. Refusing beats applying it on the wrong side.
    if (attrs.add_to && attrs.residual_pre_activation) {
        if (attrs.gated || ctx.backend != Backend::CPU) {
            return Status::unsupported;
        }
    }
    // The CUDA kernels carry four batch axes; the CPU batch walk is unbounded.
    if (ctx.backend == Backend::CUDA && input.rank() > 6) {
        return Status::unsupported;
    }

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::linear_cpu(attrs, out, std::span<const TensorView>(ins, n), ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::linear_cuda(attrs, out, std::span<const TensorView>(ins, n), ctx);
#endif
    default:
        return Status::unsupported;
    }
}

Status linear_prepack_weight_desc(const LinearAttributes& attrs, const TensorView& weight,
                           const ComputeContext& ctx, TensorDesc& out)
{
    if (weight.rank() != 2) {
        return Status::invalid_argument;
    }
    if (ctx.backend != Backend::CPU) {
#if defined(NNOPS_HAS_CUDA)
        // The CUDA integer engine's constant B: Linear is MatMul with
        // transpose_b, so it takes the same packed blob.
        if (ctx.backend == Backend::CUDA && weight.data_type() == DataType::s8) {
            MatMulAttributes ma;
            ma.transpose_b = true;
            const TensorDesc d =
                backend::cuda::matmul_packed_b_quant_desc(ma, weight.desc());
            if (d.rank != 0) {
                out = d;
                return Status::ok;
            }
        }
#endif
        return Status::unsupported;
    }

    // sme_int8: an integral output says an s8 weight will feed the integer
    // route; an fp output keeps the segmented panel blob the dequantizing route
    // reads. Other weight dtypes ignore it.
    const DataType odt = attrs.output_dtype;
    const bool sme_i8 =
        odt == DataType::s32 || odt == DataType::s8 || odt == DataType::u8;
    const TensorDesc d = backend::cpu::matmul_packed_b_desc(weight.desc(),
                                                            /*transpose_b=*/true, sme_i8);
    if (d.rank <= 0) {
        return Status::unsupported;
    }
    out = d;
    return Status::ok;
}

Status linear_prepack_weight(const LinearAttributes& attrs, const TensorView& weight,
                      TensorView& dst, const ComputeContext& ctx)
{
    if (weight.rank() != 2 || dst.is_empty()) {
        return Status::invalid_argument;
    }
    if (ctx.backend != Backend::CPU) {
#if defined(NNOPS_HAS_CUDA)
        if (ctx.backend == Backend::CUDA && weight.data_type() == DataType::s8) {
            MatMulAttributes ma;
            ma.transpose_b = true;
            const TensorDesc d =
                backend::cuda::matmul_packed_b_quant_desc(ma, weight.desc());
            if (d.rank != 0) {
                if (dst.layout() != d.layout || dst.rank() != d.rank ||
                    dst.shape(0) != d.dims[0] || dst.shape(1) != d.dims[1]) {
                    return Status::invalid_argument;
                }
                return backend::cuda::matmul_packed_b_quant_pack(ma, weight, dst, ctx);
            }
        }
#endif
        return Status::unsupported;
    }

    const DataType odt = attrs.output_dtype;
    const bool sme_i8 =
        odt == DataType::s32 || odt == DataType::s8 || odt == DataType::u8;
    const TensorDesc d = backend::cpu::matmul_packed_b_desc(weight.desc(),
                                                            /*transpose_b=*/true, sme_i8);
    if (d.rank <= 0) {
        return Status::unsupported;
    }
    if (dst.layout() != d.layout || dst.rank() != d.rank || dst.shape(0) != d.dims[0] ||
        dst.shape(1) != d.dims[1]) {
        return Status::invalid_argument;
    }
    backend::cpu::matmul_packed_b_pack(weight, dst, /*transpose_b=*/true, ctx);
    return Status::ok;
}

} // namespace nnops
