/// @file matmul.cpp
/// @brief MatMul operator dispatch.
///
/// [..., M, K] x [..., K, N] -> [..., M, N], batch dims broadcast; transpose_a
/// and transpose_b reorder the extents. An integer pair (s8/u8 A x s8 B)
/// resolves its output from output_dtype -- s32 for the raw MatMulInteger
/// accumulate, s8/u8 requantized, f32/f16 dequantized -- not from A's dtype.
///
/// matmul_prepack_weight_desc / matmul_prepack_weight are the caller-driven pair: the query
/// answers the descriptor that sizes the blob (unsupported when the B has no
/// packed form, which is an answer rather than a failure), then the fill writes
/// the caller's buffer. A float blob is cut into k segments of a divisor of K
/// (see matmul_packed_b_geom), so one segment's panels are contiguous at the
/// pack's own stride; the plan pins kc to a segment. That is why alpha, which
/// otherwise rides the RHS pack, must be 1. A Q4_0/Q4_1 weight packs into the
/// compact decode blob (same 4-bit size, transposed per 8-column group). The
/// segmented int8 blob has its panel correction block read at the call's kc, so
/// its plan pins kc to one segment instead, and only an s8 activation can read
/// it. On an SME machine a dense f32/f16 weight takes the ZA whole-K blob, and
/// an s8 weight too when the output is integral: raw B, s8 and u8 activations
/// both, and an fp output decodes it once. On CUDA the rank-2 s8 weight packs
/// into the integer engine's constant-B blob; every other CUDA B stays raw. A
/// packed B carries N but no K: matmul_validate takes K from A, and the
/// backend's numel check catches a blob packed against another K.

#include "nnops/ops/matmul.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

#include "backend/cpu/matmul/matmul.h"
#include "backend/cpu/matmul/matmul_helper.h"
#if defined(NNOPS_HAS_CUDA)
#include "backend/cuda/matmul/matmul_pack_cuda.h"
#endif

#include <vector>

namespace nnops {

NNOPS_DECLARE_CPU(MatMulAttributes, matmul_cpu)
NNOPS_DECLARE_CUDA(MatMulAttributes, matmul_cuda)

Status matmul_output_desc(const MatMulAttributes& attrs, const TensorDesc& a_desc,
                          const TensorDesc& b_desc, const TensorDesc& bias_desc, TensorDesc& out)
{
    const TensorDesc in_desc[] = {a_desc, b_desc, bias_desc};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);

    if (inputs.size() < 2 || inputs[0].rank < 2 || inputs[1].rank < 2) {
        return Status::invalid_argument;
    }
    std::vector<TensorDesc> shape =
        matmul_output_shape(attrs.transpose_a, attrs.transpose_b, inputs);

    if (is_int8_matmul(inputs[0].dtype, inputs[1].dtype)) {
        shape[0].dtype = attrs.output_dtype;
    }

    out = shape[0];
    return Status::ok;
}

Status matmul_validate(const MatMulAttributes& attrs, const TensorDesc& a_desc,
                       const TensorDesc& b_desc, const TensorDesc& bias_desc, const TensorDesc& out)
{
    const TensorDesc in_desc[] = {a_desc, b_desc, bias_desc};
    size_t n_desc = sizeof(in_desc) / sizeof(in_desc[0]);
    while (n_desc > 0 && in_desc[n_desc - 1].rank == 0) { --n_desc; }
    const std::span<const TensorDesc> inputs(in_desc, n_desc);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);

    // A, B, [bias]
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 2, 3, 1));
    if (!is_layout_supported(inputs[0].layout, LayoutSupport::Any)) {
        return Status::invalid_argument;
    }

    const auto& a = inputs[0];
    const auto& b = inputs[1];
    NNOPS_TRY(detail::check_rank(a.rank, 2));
    NNOPS_TRY(detail::check_rank(b.rank, 2));

    const int64_t k_a = attrs.transpose_a ? a.dims[static_cast<size_t>(a.rank - 2)] :
                                            a.dims[static_cast<size_t>(a.rank - 1)];
    // A packed B carries no K: its coherence is the backend's check.
    if (is_packed_matmul_b(b.layout) || is_cuda_matmul_b(b.layout)) {
        return Status::ok;
    }

    const int64_t k_b = attrs.transpose_b ? b.dims[static_cast<size_t>(b.rank - 1)] :
                                            b.dims[static_cast<size_t>(b.rank - 2)];
    return detail::require(k_a == k_b);
}

Status matmul(const MatMulAttributes& attrs, TensorView& out, TensorView a,
              TensorView b, TensorView bias, const ComputeContext& ctx)
{
    const TensorView ins[] = {a, b, bias};
    const size_t n = bias.is_empty() ? 2u : 3u;
    TensorView outs[] = {out};
    NNOPS_TRY(detail::validate_views<3>(
        ctx.backend, outs, std::span<const TensorView>(ins, n), 2, 3, 1,
        [&](std::span<const TensorDesc> i, std::span<const TensorDesc> o) {
            return matmul_validate(attrs, i[0], i[1], i.size() > 2 ? i[2] : TensorDesc{}, o[0]);
        }));

    // Backend capabilities that are not descriptor rules. The pre-activation
    // residual is a CPU-route fold; the CUDA kernels carry four batch axes, so
    // rank six is their ceiling, while the CPU batch walk is unbounded.
    if (attrs.residual_pre_activation && ctx.backend != Backend::CPU) {
        return Status::unsupported;
    }
    if (ctx.backend == Backend::CUDA && (a.rank() > 6 || b.rank() > 6)) {
        return Status::unsupported;
    }

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::matmul_cpu(attrs, out, std::span<const TensorView>(ins, n), ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::matmul_cuda(attrs, out, std::span<const TensorView>(ins, n), ctx);
#endif
    default:
        return Status::unsupported;
    }
}

Status matmul_prepack_weight_desc(const MatMulAttributes& attrs, const TensorView& weight,
                           const ComputeContext& ctx, TensorDesc& out)
{
    if (weight.rank() < 2) {
        return Status::invalid_argument;
    }
    // CUDA packs only the int8 engine's rank-2 weight; every other B stays raw.
    if (ctx.backend != Backend::CPU) {
#if defined(NNOPS_HAS_CUDA)
        // The CUDA integer engine's constant B: the k-contiguous copy, its
        // column sums and the per-channel arrays, written once at plan time.
        if (ctx.backend == Backend::CUDA && weight.data_type() == DataType::s8 &&
            weight.rank() == 2) {
            const TensorDesc d =
                backend::cuda::matmul_packed_b_quant_desc(attrs, weight.desc());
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
    const TensorDesc d =
        backend::cpu::matmul_packed_b_desc(weight.desc(), attrs.transpose_b, sme_i8);
    if (d.rank <= 0) {
        return Status::unsupported;
    }
    out = d;
    return Status::ok;
}

Status matmul_prepack_weight(const MatMulAttributes& attrs, const TensorView& weight,
                      TensorView& dst, const ComputeContext& ctx)
{
    if (weight.rank() < 2 || dst.is_empty()) {
        return Status::invalid_argument;
    }
    if (ctx.backend != Backend::CPU) {
#if defined(NNOPS_HAS_CUDA)
        if (ctx.backend == Backend::CUDA && weight.data_type() == DataType::s8 &&
            weight.rank() == 2) {
            const TensorDesc d =
                backend::cuda::matmul_packed_b_quant_desc(attrs, weight.desc());
            if (d.rank != 0) {
                if (dst.layout() != d.layout || dst.rank() != d.rank ||
                    dst.shape(0) != d.dims[0] || dst.shape(1) != d.dims[1]) {
                    return Status::invalid_argument;
                }
                return backend::cuda::matmul_packed_b_quant_pack(attrs, weight, dst, ctx);
            }
        }
#endif
        return Status::unsupported;
    }

    const DataType odt = attrs.output_dtype;
    const bool sme_i8 =
        odt == DataType::s32 || odt == DataType::s8 || odt == DataType::u8;
    const TensorDesc d =
        backend::cpu::matmul_packed_b_desc(weight.desc(), attrs.transpose_b, sme_i8);
    if (d.rank <= 0) {
        return Status::unsupported;
    }
    if (weight.data_type() != DataType::s8 && attrs.alpha != 1.0f) {
        return Status::invalid_argument;
    }
    if (dst.layout() != d.layout || dst.rank() != d.rank || dst.shape(0) != d.dims[0] ||
        dst.shape(1) != d.dims[1]) {
        return Status::invalid_argument;
    }
    backend::cpu::matmul_packed_b_pack(weight, dst, attrs.transpose_b, ctx);
    return Status::ok;
}

} // namespace nnops
