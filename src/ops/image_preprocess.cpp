/// @file image_preprocess.cpp
/// @brief Raw image/video preprocess dispatch and descriptor rules.

#include "nnops/ops/image_preprocess.hpp"

#include "dispatch.hpp"
#include "nnops/detail/assert.hpp"
#include "nnops/detail/validate.hpp"

#include <cmath>
#include <limits>

namespace nnops {

NNOPS_DECLARE_CPU(ImagePreprocessAttributes, image_preprocess_cpu)
NNOPS_DECLARE_CUDA(ImagePreprocessAttributes, image_preprocess_cuda)

namespace {

int64_t channels_of(RawImageFormat format) noexcept
{
    switch (format) {
    case RawImageFormat::RGB8: return 3;
    case RawImageFormat::RGBA8: return 4;
    case RawImageFormat::GRAY8: return 1;
    case RawImageFormat::NV12:
    case RawImageFormat::YUV420P: return 1;
    case RawImageFormat::GRAY_ALPHA8: return 2;
    }
    return 0;
}

bool valid_format(RawImageFormat format) noexcept
{
    return static_cast<uint8_t>(format) <=
           static_cast<uint8_t>(RawImageFormat::GRAY_ALPHA8);
}

Status validate_attrs(const ImagePreprocessAttributes& attrs,
                      int64_t& frame_bytes, int64_t& total_bytes)
{
    if (!valid_format(attrs.format) || attrs.width <= 0 || attrs.height <= 0 ||
        attrs.frame_count <= 0 || attrs.out_height <= 0 ||
        attrs.out_width <= 0 ||
        (attrs.output_dtype != DataType::f32 &&
         attrs.output_dtype != DataType::f16)) {
        return Status::invalid_argument;
    }
    if (static_cast<uint8_t>(attrs.mode) >
            static_cast<uint8_t>(ImagePreprocessMode::Tensor) ||
        (attrs.output_layout != TensorLayout::Dense &&
         attrs.output_layout != TensorLayout::NHWC) ||
        static_cast<uint8_t>(attrs.resize_mode) >
            static_cast<uint8_t>(ImageResizeMode::CenterCrop)) {
        return Status::invalid_argument;
    }
    if (attrs.output_channels < 1 || attrs.output_channels > 4) {
        return Status::invalid_argument;
    }
    if (attrs.mode == ImagePreprocessMode::PatchTensor) {
        if (attrs.patch_size <= 0 || attrs.temporal_patch_size <= 0 ||
            attrs.temporal_patch_size > 8 || attrs.temporal_chunks <= 0 ||
            attrs.out_height % attrs.patch_size != 0 ||
            attrs.out_width % attrs.patch_size != 0 ||
            attrs.resize_mode != ImageResizeMode::Stretch ||
            attrs.output_layout != TensorLayout::Dense ||
            attrs.output_channels != 3 || attrs.swap_rb) {
            return Status::invalid_argument;
        }
    } else {
        if (attrs.frame_count != 1 || !std::isfinite(attrs.pad_value) ||
            attrs.pad_value < 0.0f || attrs.pad_value > 255.0f ||
            !(attrs.center_crop_fraction > 0.0f) ||
            attrs.center_crop_fraction > 1.0f ||
            (attrs.swap_rb && attrs.output_channels < 3) ||
            !std::isfinite(attrs.alpha_mean) ||
            !std::isfinite(attrs.alpha_std) || attrs.alpha_std == 0.0f) {
            return Status::invalid_argument;
        }
    }
    for (int c = 0; c < 3; ++c) {
        if (!std::isfinite(attrs.mean[static_cast<size_t>(c)]) ||
            !std::isfinite(attrs.std[static_cast<size_t>(c)]) ||
            attrs.std[static_cast<size_t>(c)] == 0.0f) {
            return Status::invalid_argument;
        }
    }
    const int64_t ch = channels_of(attrs.format);
    const int64_t packed_row = attrs.width * (attrs.format == RawImageFormat::NV12 ||
                                              attrs.format == RawImageFormat::YUV420P
                                                  ? 1
                                                  : ch);
    const int64_t stride = attrs.row_stride != 0 ? attrs.row_stride : packed_row;
    if (stride < packed_row) {
        return Status::invalid_argument;
    }
    const int64_t h = attrs.height;
    const int64_t w = attrs.width;
    switch (attrs.format) {
    case RawImageFormat::RGB8:
    case RawImageFormat::RGBA8:
    case RawImageFormat::GRAY8:
    case RawImageFormat::GRAY_ALPHA8:
        if (h - 1 > std::numeric_limits<int64_t>::max() / stride ||
            (h - 1) * stride > std::numeric_limits<int64_t>::max() - w * ch) {
            return Status::invalid_argument;
        }
        frame_bytes = (h - 1) * stride + w * ch;
        break;
    case RawImageFormat::NV12: {
        const int64_t y_bytes = stride * h;
        const int64_t uv_bytes = stride * ((h + 1) / 2);
        if (stride > std::numeric_limits<int64_t>::max() / h) {
            return Status::invalid_argument;
        }
        if (uv_bytes > std::numeric_limits<int64_t>::max() - y_bytes) {
            return Status::invalid_argument;
        }
        frame_bytes = y_bytes + uv_bytes;
        break;
    }
    case RawImageFormat::YUV420P: {
        const int64_t y_bytes = stride * h;
        const int64_t c_stride = (w + 1) / 2;
        const int64_t uv_bytes = c_stride * ((h + 1) / 2) * 2;
        if (y_bytes > std::numeric_limits<int64_t>::max() - uv_bytes) {
            return Status::invalid_argument;
        }
        frame_bytes = y_bytes + uv_bytes;
        break;
    }
    }
    const int64_t frame_stride =
        attrs.frame_stride_bytes != 0 ? attrs.frame_stride_bytes : frame_bytes;
    if (frame_stride < frame_bytes) {
        return Status::invalid_argument;
    }
    if (attrs.frame_count - 1 >
        (std::numeric_limits<int64_t>::max() - frame_bytes) / frame_stride) {
        return Status::invalid_argument;
    }
    total_bytes = (attrs.frame_count - 1) * frame_stride + frame_bytes;
    return Status::ok;
}

Status validate_views(const ImagePreprocessAttributes& attrs,
                      const TensorDesc& input, const TensorDesc& out)
{
    if (input.dtype != DataType::u8 || input.layout != TensorLayout::Dense ||
        input.rank < 1) {
        return Status::unsupported;
    }
    TensorDesc expected;
    NNOPS_TRY(image_preprocess_output_desc(attrs, input, expected));
    if (out.dtype != expected.dtype || out.layout != expected.layout ||
        out.rank != expected.rank) {
        return Status::invalid_argument;
    }
    for (int64_t i = 0; i < expected.rank; ++i) {
        if (out.dims[static_cast<size_t>(i)] !=
            expected.dims[static_cast<size_t>(i)]) {
            return Status::invalid_argument;
        }
    }
    return Status::ok;
}

}  // namespace

ImageLetterboxGeometry image_letterbox_geometry(
    const ImagePreprocessAttributes& attrs) noexcept
{
    ImageLetterboxGeometry g;
    if (attrs.width <= 0 || attrs.height <= 0 || attrs.out_width <= 0 ||
        attrs.out_height <= 0) {
        return g;
    }
    const double sx = static_cast<double>(attrs.out_width) /
                      static_cast<double>(attrs.width);
    const double sy = static_cast<double>(attrs.out_height) /
                      static_cast<double>(attrs.height);
    const double scale = sx < sy ? sx : sy;
    g.resized_width = std::max<int64_t>(
        1, static_cast<int64_t>(std::llround(attrs.width * scale)));
    g.resized_height = std::max<int64_t>(
        1, static_cast<int64_t>(std::llround(attrs.height * scale)));
    g.resized_width = std::min(g.resized_width, attrs.out_width);
    g.resized_height = std::min(g.resized_height, attrs.out_height);
    g.pad_left = (attrs.out_width - g.resized_width) / 2;
    g.pad_top = (attrs.out_height - g.resized_height) / 2;
    return g;
}

ImageCenterCropGeometry image_center_crop_geometry(
    const ImagePreprocessAttributes& attrs) noexcept
{
    ImageCenterCropGeometry g;
    if (attrs.width <= 0 || attrs.height <= 0 || attrs.out_width <= 0 ||
        attrs.out_height <= 0) {
        return g;
    }
    const double frac = attrs.center_crop_fraction > 0.0f
                            ? attrs.center_crop_fraction : 1.0f;
    const double aspect = static_cast<double>(attrs.out_width) /
                          static_cast<double>(attrs.out_height);
    double cw = 0.0;
    double ch = 0.0;
    if (attrs.width >= attrs.height) {
        ch = attrs.height * frac;
        cw = ch * aspect;
        if (cw > attrs.width) {
            cw = attrs.width * frac;
            ch = cw / aspect;
        }
    } else {
        cw = attrs.width * frac;
        ch = cw / aspect;
        if (ch > attrs.height) {
            ch = attrs.height * frac;
            cw = ch * aspect;
        }
    }
    g.width = std::max<int64_t>(1, static_cast<int64_t>(std::llround(cw)));
    g.height = std::max<int64_t>(1, static_cast<int64_t>(std::llround(ch)));
    g.width = std::min(g.width, attrs.width);
    g.height = std::min(g.height, attrs.height);
    g.x = (attrs.width - g.width) / 2;
    g.y = (attrs.height - g.height) / 2;
    return g;
}

Status image_preprocess_output_desc(const ImagePreprocessAttributes& attrs,
                                    const TensorDesc& input, TensorDesc& out)
{
    if (input.dtype != DataType::u8 || input.layout != TensorLayout::Dense ||
        input.rank < 1) {
        return Status::unsupported;
    }
    int64_t frame_bytes = 0;
    int64_t total_bytes = 0;
    NNOPS_TRY(validate_attrs(attrs, frame_bytes, total_bytes));
    if (input.numel() < total_bytes) {
        return Status::invalid_argument;
    }
    out = TensorDesc{};
    out.dtype = attrs.output_dtype;
    out.layout = TensorLayout::Dense;
    if (attrs.mode == ImagePreprocessMode::Tensor) {
        const int64_t c = attrs.output_channels;
        if (c < 1 || c > 4 ||
            attrs.out_height > std::numeric_limits<int64_t>::max() / c ||
            attrs.out_height * attrs.out_width >
                std::numeric_limits<int64_t>::max() / c) {
            return Status::invalid_argument;
        }
        out.rank = 4;
        if (attrs.output_layout == TensorLayout::Dense) {
            out.dims = {1, c, attrs.out_height, attrs.out_width};
        } else {
            out.dims = {1, attrs.out_height, attrs.out_width, c};
        }
        out.layout = attrs.output_layout;
        return Status::ok;
    }
    const int64_t gh = attrs.out_height / attrs.patch_size;
    const int64_t gw = attrs.out_width / attrs.patch_size;
    if (gh <= 0 || gw <= 0 ||
        attrs.temporal_chunks > std::numeric_limits<int64_t>::max() / (gh * gw)) {
        return Status::invalid_argument;
    }
    const int64_t patch_dim =
        3 * attrs.temporal_patch_size * attrs.patch_size * attrs.patch_size;
    const int64_t rows = attrs.temporal_chunks * gh * gw;
    if (rows > std::numeric_limits<int64_t>::max() / patch_dim) {
        return Status::invalid_argument;
    }
    out.rank = 2;
    out.dims = {rows, patch_dim};
    return Status::ok;
}

Status image_preprocess(const ImagePreprocessAttributes& attrs, TensorView& out,
                        TensorView input, const ComputeContext& ctx)
{
    TensorView ins[] = {input};
    TensorView outs[] = {out};
    NNOPS_TRY(detail::check_views(ctx.backend, std::span<TensorView>(outs, 1),
                                  std::span<const TensorView>(ins, 1), 1, 1, 1));
    NNOPS_TRY(validate_views(attrs, input.desc(), out.desc()));
    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::image_preprocess_cpu(attrs, out, ins, ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::image_preprocess_cuda(attrs, out, ins, ctx);
#endif
    default:
        return Status::unsupported;
    }
}

}  // namespace nnops
