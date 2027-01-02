/// @file test_image_preprocess.cpp
/// @brief CPU tests for raw image preprocess (patch tensor + tensor mode).

#include "nnops/ops/image_preprocess.hpp"
#include "common/test_harness.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

using namespace nnops;

namespace {

TensorView u8_view(const std::vector<uint8_t>& bytes)
{
    const int64_t shape[1] = {static_cast<int64_t>(bytes.size())};
    return TensorView(std::span<const int64_t>(shape, 1), DataType::u8,
                      const_cast<uint8_t*>(bytes.data()));
}

void fill_rgb(std::vector<uint8_t>& rgb, int64_t w, int64_t h, uint8_t r,
              uint8_t g, uint8_t b)
{
    rgb.resize(static_cast<size_t>(w * h * 3));
    for (int64_t i = 0; i < w * h; ++i) {
        rgb[static_cast<size_t>(i * 3 + 0)] = r;
        rgb[static_cast<size_t>(i * 3 + 1)] = g;
        rgb[static_cast<size_t>(i * 3 + 2)] = b;
    }
}

}  // namespace

NNOPS_TEST(image_preprocess_patch_basic)
{
    std::vector<uint8_t> rgb;
    fill_rgb(rgb, 4, 4, 10, 20, 30);
    ImagePreprocessAttributes attrs;
    attrs.format = RawImageFormat::RGB8;
    attrs.width = 4;
    attrs.height = 4;
    attrs.out_height = 4;
    attrs.out_width = 4;
    attrs.patch_size = 2;
    attrs.temporal_patch_size = 2;
    attrs.temporal_chunks = 1;
    attrs.mean = {0.0f, 0.0f, 0.0f};
    attrs.std = {1.0f, 1.0f, 1.0f};
    attrs.output_dtype = DataType::f32;

    TensorView in = u8_view(rgb);
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(image_preprocess_output_desc(attrs, in.desc(), out_desc),
                    Status::ok);
    NNOPS_EXPECT_EQ(out_desc.rank, 2);
    NNOPS_EXPECT_EQ(out_desc.dims[0], 4);
    NNOPS_EXPECT_EQ(out_desc.dims[1], 3 * 2 * 2 * 2);
    std::vector<float> out_buf(static_cast<size_t>(out_desc.numel()));
    TensorView out(std::span<const int64_t>(out_desc.dims.data(), out_desc.rank), DataType::f32, out_buf.data());
    ComputeContext ctx;
    NNOPS_EXPECT_EQ(image_preprocess(attrs, out, in, ctx), Status::ok);
    for (int64_t c = 0; c < 3; ++c) {
        const float expected[3] = {10.0f / 255.0f, 20.0f / 255.0f, 30.0f / 255.0f};
        for (int64_t i = 0; i < 4; ++i) {
            const int64_t idx = c * 8 + i;
            NNOPS_EXPECT_NEAR(out_buf[static_cast<size_t>(idx)], expected[c], 1e-6f);
        }
    }
    attrs.output_dtype = DataType::f16;
    TensorDesc f16_desc;
    NNOPS_EXPECT_EQ(image_preprocess_output_desc(attrs, in.desc(), f16_desc),
                    Status::ok);
    std::vector<uint16_t> f16_buf(static_cast<size_t>(f16_desc.numel()));
    TensorView f16_out(std::span<const int64_t>(f16_desc.dims.data(), f16_desc.rank), DataType::f16, f16_buf.data());
    NNOPS_EXPECT_EQ(image_preprocess(attrs, f16_out, in, ctx), Status::ok);
}

NNOPS_TEST(image_preprocess_tensor_modes)
{
    std::vector<uint8_t> rgb;
    fill_rgb(rgb, 4, 2, 10, 20, 30);
    ImagePreprocessAttributes attrs;
    attrs.format = RawImageFormat::RGB8;
    attrs.width = 4;
    attrs.height = 2;
    attrs.out_height = 2;
    attrs.out_width = 2;
    attrs.mode = ImagePreprocessMode::Tensor;
    attrs.output_layout = TensorLayout::Dense;
    attrs.mean = {0.5f, 0.5f, 0.5f};
    attrs.std = {0.5f, 0.5f, 0.5f};
    TensorView in = u8_view(rgb);

    TensorDesc desc;
    NNOPS_EXPECT_EQ(image_preprocess_output_desc(attrs, in.desc(), desc), Status::ok);
    NNOPS_EXPECT_EQ(desc.dims[0], 1);
    NNOPS_EXPECT_EQ(desc.dims[1], 3);
    NNOPS_EXPECT_EQ(desc.dims[2], 2);
    NNOPS_EXPECT_EQ(desc.dims[3], 2);
    NNOPS_EXPECT_EQ(desc.layout, TensorLayout::Dense);
    std::vector<float> buf(static_cast<size_t>(desc.numel()));
    TensorView out(std::span<const int64_t>(desc.dims.data(), desc.rank), DataType::f32, buf.data());
    ComputeContext ctx;
    NNOPS_EXPECT_EQ(image_preprocess(attrs, out, in, ctx), Status::ok);
    const float expected[3] = {
        (10.0f / 255.0f - 0.5f) / 0.5f,
        (20.0f / 255.0f - 0.5f) / 0.5f,
        (30.0f / 255.0f - 0.5f) / 0.5f,
    };
    for (int c = 0; c < 3; ++c) {
        NNOPS_EXPECT_NEAR(buf[static_cast<size_t>(c * 4)], expected[c], 1e-5f);
    }

    // Letterbox: 4x2 -> 4x4, rows 1..2 content, pad 114.
    attrs.out_height = 4;
    attrs.out_width = 4;
    attrs.resize_mode = ImageResizeMode::Letterbox;
    attrs.pad_value = 114.0f;
    attrs.mean = {0.0f, 0.0f, 0.0f};
    attrs.std = {1.0f, 1.0f, 1.0f};
    TensorDesc lb_desc;
    NNOPS_EXPECT_EQ(image_preprocess_output_desc(attrs, in.desc(), lb_desc),
                    Status::ok);
    std::vector<float> lb_buf(static_cast<size_t>(lb_desc.numel()));
    TensorView lb_out(std::span<const int64_t>(lb_desc.dims.data(), lb_desc.rank), DataType::f32, lb_buf.data());
    NNOPS_EXPECT_EQ(image_preprocess(attrs, lb_out, in, ctx), Status::ok);
    const ImageLetterboxGeometry g = image_letterbox_geometry(attrs);
    NNOPS_EXPECT_EQ(g.resized_width, 4);
    NNOPS_EXPECT_EQ(g.resized_height, 2);
    NNOPS_EXPECT_EQ(g.pad_top, 1);
    NNOPS_EXPECT_NEAR(lb_buf[0], 114.0f / 255.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(lb_buf[static_cast<size_t>(1 * 4 + 0)], 10.0f / 255.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(lb_buf[static_cast<size_t>(3 * 4 + 3)], 114.0f / 255.0f, 1e-6f);

    // NHWC output.
    attrs.resize_mode = ImageResizeMode::Stretch;
    attrs.out_height = 2;
    attrs.out_width = 2;
    attrs.output_layout = TensorLayout::NHWC;
    TensorDesc nhwc_desc;
    NNOPS_EXPECT_EQ(image_preprocess_output_desc(attrs, in.desc(), nhwc_desc),
                    Status::ok);
    NNOPS_EXPECT_EQ(nhwc_desc.layout, TensorLayout::NHWC);
    NNOPS_EXPECT_EQ(nhwc_desc.dims[3], 3);
    std::vector<float> nhwc_buf(static_cast<size_t>(nhwc_desc.numel()));
    TensorView nhwc_out(std::span<const int64_t>(nhwc_desc.dims.data(), nhwc_desc.rank), DataType::f32, nhwc_buf.data(),
                        TensorLayout::NHWC);
    NNOPS_EXPECT_EQ(image_preprocess(attrs, nhwc_out, in, ctx), Status::ok);
    NNOPS_EXPECT_NEAR(nhwc_buf[0], 10.0f / 255.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(nhwc_buf[1], 20.0f / 255.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(nhwc_buf[2], 30.0f / 255.0f, 1e-6f);
}

NNOPS_TEST(image_preprocess_errors)
{
    std::vector<uint8_t> rgb;
    fill_rgb(rgb, 4, 2, 1, 2, 3);
    ImagePreprocessAttributes attrs;
    attrs.format = RawImageFormat::RGB8;
    attrs.width = 4;
    attrs.height = 2;
    attrs.out_height = 2;
    attrs.out_width = 2;
    attrs.mode = ImagePreprocessMode::Tensor;
    TensorView in = u8_view(rgb);
    TensorDesc desc;
    NNOPS_EXPECT_EQ(image_preprocess_output_desc(attrs, in.desc(), desc), Status::ok);
    // Truncate input bytes -> invalid_argument.
    std::vector<uint8_t> short_buf(3);
    TensorView short_in = u8_view(short_buf);
    NNOPS_EXPECT_EQ(image_preprocess_output_desc(attrs, short_in.desc(), desc),
                    Status::invalid_argument);
    // Mismatched output dtype -> invalid_argument.
    std::vector<float> buf(static_cast<size_t>(desc.numel()));
    TensorView wrong(std::span<const int64_t>(desc.dims.data(), desc.rank), DataType::f16, buf.data());
    ComputeContext ctx;
    NNOPS_EXPECT_EQ(image_preprocess(attrs, wrong, in, ctx),
                    Status::invalid_argument);
}
