/// @file deformable_conv2d.cpp
/// @brief DeformableConv2D operator dispatch — descriptor checks, the weight
///        prepack pair, and backend binding.
///
/// The contract is ONNX DeformConv in channel-last form: NHWC input, HWIO
/// filter, NHWC offset/mask ordered (offset_group, kh, kw[, dy/dx]) per output
/// pixel, bilinear sampling with per-corner zero padding.
///
/// The optional prepack repacks the raw HWIO filter [KH, KW, IC/G, OC] — whose
/// per-group column slice strides by the full OC — into a dense per-group
/// matrix [G, KH*KW*IC/G, OC/G] (layout PackedDeformHWIO). compute() accepts
/// either form; the output is bit-identical.

#include "nnops/ops/deformable_conv2d.hpp"
#include "dispatch.hpp"
#include "nnops/detail/assert.hpp"
#include "nnops/detail/shape_inference.hpp"
#include "nnops/detail/half.hpp"
#if defined(NNOPS_HAS_CUDA)
#include "backend/cuda/conv/deformable_conv2d_cuda.h"
#endif

#include <array>
#include <cstring>
#include <vector>

namespace nnops {

NNOPS_DECLARE_CPU(DeformableConv2DAttributes, deformable_conv2d_cpu)
NNOPS_DECLARE_CUDA(DeformableConv2DAttributes, deformable_conv2d_cuda)

namespace {

int auto_pad_code(DeformableConv2DAttributes::AutoPad ap) noexcept
{
    return static_cast<int>(ap);
}

bool pads_non_negative(const DeformableConv2DAttributes& attrs) noexcept
{
    return attrs.padding[0] >= 0 && attrs.padding[1] >= 0 &&
           attrs.padding_begin[0] >= 0 && attrs.padding_begin[1] >= 0 &&
           attrs.padding_end[0] >= 0 && attrs.padding_end[1] >= 0;
}

Status prepack_check(const DeformableConv2DAttributes& attrs, const TensorDesc& w,
                     int64_t& G, int64_t& K, int64_t& OCG)
{
    if (w.rank != 4 || w.layout != TensorLayout::HWIO) {
        return Status::invalid_argument;
    }
    if (w.dtype != DataType::f32 && w.dtype != DataType::f16) {
        return Status::unsupported;
    }
    NNOPS_TRY(detail::require(attrs.kernel_size[0] > 0 && attrs.kernel_size[1] > 0 &&
                              attrs.stride[0] > 0 && attrs.stride[1] > 0 &&
                              attrs.dilation[0] > 0 && attrs.dilation[1] > 0 &&
                              attrs.groups > 0 && attrs.offset_groups > 0));
    const int64_t KH = w.dims[0];
    const int64_t KW = w.dims[1];
    const int64_t ICG = w.dims[2];
    const int64_t OC = w.dims[3];
    NNOPS_TRY(detail::require(KH == attrs.kernel_size[0] && KW == attrs.kernel_size[1]));
    G = attrs.groups;
    NNOPS_TRY(detail::require(ICG > 0 && OC > 0 && OC % G == 0));
    K = KH * KW * ICG;
    OCG = OC / G;
    return Status::ok;
}

template <typename T>
void pack_weight_impl(const TensorView& weight, TensorView& dst, const ComputeContext& ctx,
                      int64_t G, int64_t K, int64_t OC, int64_t OCG)
{
    const T* src = weight.ptr<T>();
    T* out = dst.ptr<T>();
    const int64_t dst_g = dst.stride_elems(0);
    const int64_t dst_row = dst.stride_elems(1);
    ctx.cpu.run(0, G * K, [&](int64_t r) {
        const int64_t g = r / K;
        const int64_t k = r % K;
        const T* srow = src + k * OC + g * OCG;
        T* drow = out + g * dst_g + k * dst_row;
        std::memcpy(drow, srow, static_cast<size_t>(OCG) * sizeof(T));
    });
}

}  // namespace

Status deformable_conv2d_output_desc(const DeformableConv2DAttributes& attrs,
                                     const TensorDesc& input, const TensorDesc& weight,
                                     const TensorDesc& offset, const TensorDesc& bias,
                                     const TensorDesc& mask, TensorDesc& out)
{
    (void)offset;
    (void)bias;
    (void)mask;
    if (input.rank != 4) {
        return Status::invalid_argument;
    }
    NNOPS_TRY(detail::require(attrs.kernel_size[0] > 0 && attrs.kernel_size[1] > 0 &&
                              attrs.stride[0] > 0 && attrs.stride[1] > 0 &&
                              attrs.dilation[0] > 0 && attrs.dilation[1] > 0));

    int64_t OC = 0;
    if (weight.layout == TensorLayout::HWIO) {
        if (weight.rank != 4) {
            return Status::invalid_argument;
        }
        OC = weight.dims[3];
    } else if (weight.layout == TensorLayout::PackedDeformHWIO) {
        if (weight.rank != 3 || weight.dims[0] <= 0 || weight.dims[2] <= 0) {
            return Status::invalid_argument;
        }
        OC = weight.dims[0] * weight.dims[2];
    } else {
        return Status::invalid_argument;
    }

    std::array<int64_t, 2> pb = {0, 0};
    std::array<int64_t, 2> pe = {0, 0};
    if (attrs.auto_pad == DeformableConv2DAttributes::AutoPad::NOTSET) {
        pb = {pad_begin(attrs, 0), pad_begin(attrs, 1)};
        pe = {pad_end(attrs, 0), pad_end(attrs, 1)};
    }
    const int ap = auto_pad_code(attrs.auto_pad);
    out = TensorDesc{};
    out.rank = 4;
    out.layout = input.layout;
    out.dtype = input.dtype;
    out.dims.resize(4);
    out.dims[0] = input.dims[0];
    out.dims[3] = OC;
    out.dims[1] = compute_spatial_output_size(input.dims[1], attrs.kernel_size[0],
                                              attrs.stride[0], attrs.dilation[0], pb[0], pe[0],
                                              ap);
    out.dims[2] = compute_spatial_output_size(input.dims[2], attrs.kernel_size[1],
                                              attrs.stride[1], attrs.dilation[1], pb[1], pe[1],
                                              ap);
    return Status::ok;
}

Status deformable_conv2d_validate(const DeformableConv2DAttributes& attrs,
                                  const TensorDesc& input, const TensorDesc& weight,
                                  const TensorDesc& offset, const TensorDesc& bias,
                                  const TensorDesc& mask, const TensorDesc& out)
{
    const bool has_bias = bias.rank != 0;
    const bool has_mask = mask.rank != 0;
    const bool packed = weight.layout == TensorLayout::PackedDeformHWIO;
    const bool raw = weight.layout == TensorLayout::HWIO;

    NNOPS_TRY(detail::require(input.rank == 4 && offset.rank == 4));
    NNOPS_TRY(detail::require(is_channel_last(input.layout) &&
                              is_channel_last(offset.layout)));
    NNOPS_TRY(detail::require((raw && weight.rank == 4) || (packed && weight.rank == 3)));
    if (has_mask) {
        NNOPS_TRY(detail::require(mask.rank == 4 && is_channel_last(mask.layout)));
    }
    if (has_bias) {
        NNOPS_TRY(detail::require(bias.rank == 1));
    }

    // CPU f32/f16 only for now; every operand shares the activation's dtype.
    const DataType dt = input.dtype;
    if (dt != DataType::f32 && dt != DataType::f16) {
        return Status::unsupported;
    }
    if (weight.dtype != dt || offset.dtype != dt || out.dtype != dt) {
        return Status::invalid_argument;
    }
    if (has_bias && bias.dtype != dt) {
        return Status::invalid_argument;
    }
    if (has_mask && mask.dtype != dt) {
        return Status::invalid_argument;
    }

    NNOPS_TRY(detail::require(attrs.kernel_size[0] > 0 && attrs.kernel_size[1] > 0 &&
                              attrs.stride[0] > 0 && attrs.stride[1] > 0 &&
                              attrs.dilation[0] > 0 && attrs.dilation[1] > 0 &&
                              attrs.groups > 0 && attrs.offset_groups > 0));
    NNOPS_TRY(detail::require(pads_non_negative(attrs)));

    const int64_t N = input.dims[0];
    const int64_t IC = input.dims[3];
    const int64_t KH = attrs.kernel_size[0];
    const int64_t KW = attrs.kernel_size[1];
    const int64_t karea = KH * KW;
    const int64_t G = attrs.groups;
    const int64_t OG = attrs.offset_groups;

    int64_t ICG = 0;
    int64_t OC = 0;
    if (raw) {
        NNOPS_TRY(detail::require(weight.dims[0] == KH && weight.dims[1] == KW));
        ICG = weight.dims[2];
        OC = weight.dims[3];
    } else {
        NNOPS_TRY(detail::require(weight.dims[0] == G && weight.dims[1] > 0 &&
                                  weight.dims[1] % karea == 0 && weight.dims[2] > 0));
        ICG = weight.dims[1] / karea;
        OC = G * weight.dims[2];
    }
    NNOPS_TRY(detail::require(N >= 0 && input.dims[1] > 0 && input.dims[2] > 0 && IC > 0 &&
                              OC > 0 && ICG > 0));
    NNOPS_TRY(detail::require(IC % G == 0 && OC % G == 0 && IC % OG == 0));
    NNOPS_TRY(detail::require(ICG == IC / G));

    TensorDesc expected;
    NNOPS_TRY(deformable_conv2d_output_desc(attrs, input, weight, offset, bias, mask, expected));
    const int64_t OH = expected.dims[1];
    const int64_t OW = expected.dims[2];
    NNOPS_TRY(detail::require(OH >= 0 && OW >= 0));

    NNOPS_TRY(detail::require(offset.dims[0] == N && offset.dims[1] == OH &&
                              offset.dims[2] == OW && offset.dims[3] == 2 * OG * karea));
    if (has_mask) {
        NNOPS_TRY(detail::require(mask.dims[0] == N && mask.dims[1] == OH &&
                                  mask.dims[2] == OW && mask.dims[3] == OG * karea));
    }
    if (has_bias) {
        NNOPS_TRY(detail::require(bias.dims[0] == OC));
    }

    NNOPS_TRY(detail::require(out.rank == 4 && out.layout == input.layout));
    for (int64_t d = 0; d < 4; ++d) {
        NNOPS_TRY(detail::require(expected.dims[static_cast<size_t>(d)] ==
                                  out.dims[static_cast<size_t>(d)]));
    }
    return Status::ok;
}

Status deformable_conv2d(const DeformableConv2DAttributes& attrs_in, TensorView& out,
                         TensorView input, TensorView weight, TensorView offset,
                         TensorView bias, TensorView mask, const ComputeContext& ctx)
{
    if (out.is_empty() || input.is_empty() || weight.is_empty() || offset.is_empty()) {
        return Status::invalid_argument;
    }
    const TensorDesc b_desc = bias.is_empty() ? TensorDesc{} : bias.desc();
    const TensorDesc m_desc = mask.is_empty() ? TensorDesc{} : mask.desc();
    NNOPS_TRY(deformable_conv2d_validate(attrs_in, input.desc(), weight.desc(), offset.desc(),
                                         b_desc, m_desc, out.desc()));

    DeformableConv2DAttributes attrs = attrs_in;
    if (attrs.auto_pad != DeformableConv2DAttributes::AutoPad::NOTSET) {
        const int ap = auto_pad_code(attrs.auto_pad);
        const auto& kh = attrs.kernel_size[0];
        const auto& kw = attrs.kernel_size[1];
        const auto& sh = attrs.stride[0];
        const auto& sw = attrs.stride[1];
        const auto& dh = attrs.dilation[0];
        const auto& dw = attrs.dilation[1];
        attrs.padding[0] = resolve_leading_padding(input.shape(1), kh, sh, dh, attrs.padding[0], ap);
        attrs.padding[1] = resolve_leading_padding(input.shape(2), kw, sw, dw, attrs.padding[1], ap);
        attrs.padding_begin = {0, 0};
        attrs.padding_end = {0, 0};
        attrs.auto_pad = DeformableConv2DAttributes::AutoPad::NOTSET;
    }

    const TensorView ins[] = {input, weight, offset, bias, mask};
    const std::span<const TensorView> view_in(ins, 5);
    if (ctx.backend == Backend::CPU) {
        return backend::cpu::deformable_conv2d_cpu(attrs, out, view_in, ctx);
    }
#if defined(NNOPS_HAS_CUDA)
    if (ctx.backend == Backend::CUDA) {
        return backend::cuda::deformable_conv2d_cuda(attrs, out, view_in, ctx);
    }
#endif
    return Status::unsupported;
}

Status deformable_conv2d_prepack_weight_desc(const DeformableConv2DAttributes& attrs,
                                             const TensorView& weight,
                                             const ComputeContext& ctx, TensorDesc& out)
{
    if (ctx.backend == Backend::CUDA) {
#if !defined(NNOPS_HAS_CUDA)
        return Status::unsupported;
#endif
    } else if (ctx.backend != Backend::CPU) {
        return Status::unsupported;
    }
    int64_t G = 0, K = 0, OCG = 0;
    NNOPS_TRY(prepack_check(attrs, weight.desc(), G, K, OCG));
    out = TensorDesc{};
    out.rank = 3;
    out.dims.resize(3);
    out.dims[0] = G;
    out.dims[1] = K;
    out.dims[2] = OCG;
    out.layout = TensorLayout::PackedDeformHWIO;
    out.dtype = weight.data_type();
    out.row_stride_elems = OCG;
    return Status::ok;
}

Status deformable_conv2d_prepack_weight(const DeformableConv2DAttributes& attrs,
                                        const TensorView& weight, TensorView& dst,
                                        const ComputeContext& ctx)
{
    if (ctx.backend != Backend::CPU && ctx.backend != Backend::CUDA) {
        return Status::unsupported;
    }
    if (ctx.backend == Backend::CUDA) {
#if !defined(NNOPS_HAS_CUDA)
        return Status::unsupported;
#endif
    }
    if (dst.is_empty()) {
        return Status::invalid_argument;
    }
    int64_t G = 0, K = 0, OCG = 0;
    NNOPS_TRY(prepack_check(attrs, weight.desc(), G, K, OCG));
    if (dst.layout() != TensorLayout::PackedDeformHWIO || dst.rank() != 3 ||
        dst.shape(0) != G || dst.shape(1) != K || dst.shape(2) != OCG ||
        dst.data_type() != weight.data_type()) {
        return Status::invalid_argument;
    }
#if defined(NNOPS_HAS_CUDA)
    if (ctx.backend == Backend::CUDA) {
        return backend::cuda::deformable_conv2d_prepack_weight_cuda(attrs, weight, dst, ctx);
    }
#endif
    const int64_t OC = G * OCG;
    if (weight.data_type() == DataType::f32) {
        pack_weight_impl<float>(weight, dst, ctx, G, K, OC, OCG);
        return Status::ok;
    }
    if (weight.data_type() == DataType::f16) {
        pack_weight_impl<backend::cpu::half>(weight, dst, ctx, G, K, OC, OCG);
        return Status::ok;
    }
    return Status::unsupported;
}

}  // namespace nnops
