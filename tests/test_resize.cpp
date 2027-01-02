/// @file test_resize.cpp
/// @brief Tests for the Resize (interpolation) operator on NHWC/NDHWC tensors.
///
/// The CPU tests go through the free function: dense in -> NHWC view -> resize
/// -> dense copy -> compare with the scalar reference, which reads dense order.
/// The CUDA cases at the end compare against the CPU route on the same NHWC
/// tensors.

#include "nnops/ops/resize.hpp"
#include "common/test_harness.hpp"
#include "common/random_tensor.hpp"
#include "common/compare.hpp"
#include "common/test_helpers.hpp"
#include "common/channel_last.hpp"

#include <algorithm>
#include <span>
#include <vector>
#include <cmath>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_test_helper.hpp"

using namespace nnops;

namespace {

/// The two calls every case makes: the descriptor query, then the run
/// keeps the one-element list the test bodies index.
std::vector<TensorDesc> resize_desc(const ResizeAttributes& attrs,
                                    std::span<const TensorDesc> inputs)
{
    TensorDesc out;
    if (!is_ok(resize_output_desc(attrs, inputs, out))) {
        return {};
    }
    return {out};
}

Status resize_run(const ResizeAttributes& attrs, TensorView& out,
                  std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return resize(attrs, out, inputs[0], ctx);
}

Status resize_run(const ResizeAttributes& attrs, std::span<TensorView> outs,
                  std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return resize(attrs, outs[0], inputs[0], ctx);
}

}  // namespace

// Scalar reference, in dense order — the ground truth.
namespace nnops::backend::cpu::reference {
    void resize_ref(const ResizeAttributes& attrs,
                    TensorView& output,
                    std::span<const TensorView> inputs,
                    const ComputeContext& ctx);
}

namespace {

/// Dense [N, C, spatial...] dims → channel-last [N, spatial..., C].
std::vector<int64_t> to_cl_shape(const std::vector<int64_t>& dense)
{
    const size_t rank = dense.size();
    std::vector<int64_t> cl(rank);
    cl[0] = dense[0];
    for (size_t d = 2; d < rank; ++d) { cl[d - 1] = dense[d]; }
    cl[rank - 1] = dense[1];
    return cl;
}

/// 2D+3D roundtrip: convert -> resize -> convert back -> compare with the
/// reference.
void test_nhwc_vs_dense(const std::vector<int64_t>& in_shape,
                          const ResizeAttributes& attrs)
{
    const int64_t rank = static_cast<int64_t>(in_shape.size());
    const int64_t srank = rank - 2;  // 2 or 3

    const TensorLayout channel_first_layout = TensorLayout::Dense;
    const TensorLayout cl_layout = (srank == 3) ? TensorLayout::NDHWC : TensorLayout::NHWC;

    auto [in_vec, in_default] = test::make_random_tensor(in_shape);
    TensorView in_channel_first(in_default.shape_span(), DataType::f32,
                         in_default.ptr<float>(), channel_first_layout);

    std::vector<int64_t> oshape_ref = in_shape;
    if (srank == 3) {
        oshape_ref[2] = attrs.output_size[0];
        oshape_ref[3] = attrs.output_size[1];
        oshape_ref[4] = attrs.output_size[2];
    } else {
        oshape_ref[2] = attrs.output_size[1];
        oshape_ref[3] = attrs.output_size[2];
    }

    size_t ref_elems = 1;
    for (auto d : oshape_ref) {
        ref_elems *= static_cast<size_t>(d);
    }
    std::vector<float> ref_out(ref_elems);
    TensorView out_ref(oshape_ref, DataType::f32, ref_out.data(), channel_first_layout);

    const float prefill_val = 0.5f;
    if (attrs.add_to) {
        for (auto& v : ref_out) {
            v = prefill_val;
        }
    }

    {
        ComputeContext ctx;
        const TensorView ref_ins[] = {in_channel_first};
        backend::cpu::reference::resize_ref(attrs, out_ref, ref_ins, ctx);
    }

    {
        const int64_t N = in_shape[0];
        const int64_t C = in_shape[1];
        const int64_t in_S = in_channel_first.numel() / (N * C);
        std::vector<float> cl_buf = test::to_channel_last(
            std::span<const float>(in_channel_first.ptr<float>(),
                                   static_cast<size_t>(in_channel_first.numel())),
            N, C, in_S);
        const std::vector<int64_t> in_cl_shape = to_cl_shape(in_shape);
        TensorView in_cl(std::span<const int64_t>(in_cl_shape.data(), in_cl_shape.size()),
                         DataType::f32, cl_buf.data(), cl_layout);

        NNOPS_EXPECT_EQ(in_cl.rank(), rank);
        NNOPS_EXPECT_EQ(in_cl.layout(), cl_layout);
        NNOPS_EXPECT_EQ(in_cl.data_type(), DataType::f32);
        NNOPS_EXPECT_EQ(in_cl.shape(0), in_shape[0]);
        NNOPS_EXPECT_EQ(in_cl.shape(rank - 1), in_shape[1]);   // C is last

        auto pd = in_cl.desc();
        const TensorDesc resize_in[] = {pd};
        auto resize_descs = resize_desc(attrs, resize_in);

        NNOPS_EXPECT_EQ(resize_descs[0].rank, rank);
        NNOPS_EXPECT_EQ(resize_descs[0].layout, cl_layout);
        NNOPS_EXPECT_EQ(resize_descs[0].dtype, DataType::f32);
        NNOPS_EXPECT_EQ(resize_descs[0].dims[0], in_shape[0]);  // N unchanged
        NNOPS_EXPECT_EQ(resize_descs[0].dims[rank - 1], in_shape[1]);  // C unchanged
        if (srank == 3) {
            NNOPS_EXPECT_EQ(resize_descs[0].dims[1], attrs.output_size[0]);
            NNOPS_EXPECT_EQ(resize_descs[0].dims[2], attrs.output_size[1]);
            NNOPS_EXPECT_EQ(resize_descs[0].dims[3], attrs.output_size[2]);
        } else {
            NNOPS_EXPECT_EQ(resize_descs[0].dims[1], attrs.output_size[1]);
            NNOPS_EXPECT_EQ(resize_descs[0].dims[2], attrs.output_size[2]);
        }

        std::vector<float> resize_buf(static_cast<size_t>(resize_descs[0].numel()));
        if (attrs.add_to) {
            std::fill(resize_buf.begin(), resize_buf.end(), prefill_val);
        }
        TensorView out_cl(std::span<const int64_t>(resize_descs[0].dims.data(),
                                                   static_cast<size_t>(resize_descs[0].rank)),
                          DataType::f32, resize_buf.data(), cl_layout);
        const TensorView resize_ins[] = {in_cl};
        resize_run(attrs, out_cl, resize_ins);

        const int64_t out_N = out_cl.shape(0);
        const int64_t out_C = out_cl.shape(rank - 1);
        const int64_t out_S = out_cl.numel() / (out_N * out_C);
        std::vector<float> res_buf = test::to_channel_first(
            std::span<const float>(out_cl.ptr<float>(), static_cast<size_t>(out_cl.numel())),
            out_N, out_C, out_S);
        // The converted buffer is dense [N, C, spatial...].
        std::vector<int64_t> res_dims(static_cast<size_t>(rank));
        res_dims[0] = out_N;
        res_dims[1] = out_C;
        for (int64_t d = 1; d + 1 < rank; ++d) {
            res_dims[static_cast<size_t>(d + 1)] = out_cl.shape(d);
        }
        TensorView res_channel_first(std::span<const int64_t>(res_dims.data(), res_dims.size()),
                                     DataType::f32, res_buf.data(), channel_first_layout);

        const float tol = (attrs.mode == ResizeMode::Nearest) ? 1e-4f : 1e-3f;
        NNOPS_EXPECT_TRUE(test::allclose(res_channel_first, out_ref, tol, tol));
    }
}

/// convert -> resize -> convert back, then hand the dense-order result to the
/// caller's validator.
template <typename ValidateFn>
void run_resize_roundtrip(const std::vector<int64_t>& in_shape,
                           const std::vector<int64_t>& out_shape,
                           const std::vector<float>& in_data,
                           const ResizeAttributes& attrs,
                           ValidateFn validate_fn)
{
    const int64_t rank = static_cast<int64_t>(in_shape.size());
    const int64_t srank = rank - 2;
    const TensorLayout channel_first_layout = TensorLayout::Dense;
    const TensorLayout cl_layout = (srank == 3) ? TensorLayout::NDHWC : TensorLayout::NHWC;

    // TensorView takes a mutable buffer; copy the const input.
    std::vector<float> in_buf = in_data;
    TensorView in_channel_first(std::span<const int64_t>(in_shape), DataType::f32, in_buf.data(), channel_first_layout);

    const int64_t N = in_shape[0];
    const int64_t C = in_shape[1];
    const int64_t in_S = in_channel_first.numel() / (N * C);
    std::vector<float> cl_buf = test::to_channel_last(
        std::span<const float>(in_channel_first.ptr<float>(),
                               static_cast<size_t>(in_channel_first.numel())),
        N, C, in_S);
    const std::vector<int64_t> in_cl_shape = to_cl_shape(in_shape);
    TensorView in_cl(std::span<const int64_t>(in_cl_shape.data(), in_cl_shape.size()),
                     DataType::f32, cl_buf.data(), cl_layout);

    NNOPS_EXPECT_EQ(in_cl.rank(), rank);
    NNOPS_EXPECT_EQ(in_cl.layout(), cl_layout);
    NNOPS_EXPECT_EQ(in_cl.data_type(), DataType::f32);

    auto pd = in_cl.desc();
    const TensorDesc resize_in[] = {pd};
    auto resize_descs = resize_desc(attrs, resize_in);

    NNOPS_EXPECT_EQ(resize_descs[0].rank, rank);
    NNOPS_EXPECT_EQ(resize_descs[0].layout, cl_layout);
    NNOPS_EXPECT_EQ(resize_descs[0].dtype, DataType::f32);

    std::vector<float> resize_buf(static_cast<size_t>(resize_descs[0].numel()));
    TensorView out_cl(std::span<const int64_t>(resize_descs[0].dims.data(),
                                               static_cast<size_t>(resize_descs[0].rank)),
                      DataType::f32, resize_buf.data(), cl_layout);
    const TensorView resize_ins[] = {in_cl};
    resize_run(attrs, out_cl, resize_ins);

    const int64_t out_N = out_cl.shape(0);
    const int64_t out_C = out_cl.shape(rank - 1);
    const int64_t out_S = out_cl.numel() / (out_N * out_C);
    std::vector<float> res_buf = test::to_channel_first(
        std::span<const float>(out_cl.ptr<float>(), static_cast<size_t>(out_cl.numel())),
        out_N, out_C, out_S);
    // The converted buffer is dense [N, C, spatial...].
    std::vector<int64_t> res_dims(static_cast<size_t>(rank));
    res_dims[0] = out_N;
    res_dims[1] = out_C;
    for (int64_t d = 1; d + 1 < rank; ++d) {
        res_dims[static_cast<size_t>(d + 1)] = out_cl.shape(d);
    }
    TensorView res_channel_first(std::span<const int64_t>(res_dims.data(), res_dims.size()),
                                 DataType::f32, res_buf.data(), channel_first_layout);

    validate_fn(res_channel_first);
}

}  // anonymous namespace

// ============================================================
// 2D Nearest-neighbor hand-verified tests
// ============================================================

NNOPS_TEST(resize_2d_nearest_upsample) {
    const std::vector<int64_t> ishape = {1, 1, 2, 2};
    const std::vector<int64_t> oshape = {1, 1, 4, 4};
    const std::vector<float> in_data = {1, 2, 3, 4};

    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {0, 4, 4};

    // scale=0.5, src = dst*0.5; the ONNX default (round_prefer_floor) maps the
    // coordinates {0, 0.5, 1, 1.5} to {0, 0, 1, 1}, so each input pixel fills a
    // 2x2 block.
    run_resize_roundtrip(ishape, oshape, in_data, attrs, [](const TensorView& result) {
        const float* r = result.ptr<float>();
        NNOPS_EXPECT_NEAR(r[0],  1.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[3],  2.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[4],  1.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[7],  2.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[12], 3.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[15], 4.0f, 1e-6f);
    });
}

NNOPS_TEST(resize_2d_nearest_upsample_round_prefer_ceil) {
    // The same geometry with ties rounded up: {0, 0.5, 1, 1.5} → {0, 1, 1, 1}.
    const std::vector<int64_t> ishape = {1, 1, 2, 2};
    const std::vector<int64_t> oshape = {1, 1, 4, 4};
    const std::vector<float> in_data = {1, 2, 3, 4};

    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.nearest_mode = NearestMode::RoundPreferCeil;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {0, 4, 4};

    run_resize_roundtrip(ishape, oshape, in_data, attrs, [](const TensorView& result) {
        const float* r = result.ptr<float>();
        NNOPS_EXPECT_NEAR(r[0],  1.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[3],  2.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[4],  3.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[7],  4.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[12], 3.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[15], 4.0f, 1e-6f);
    });
}

NNOPS_TEST(resize_2d_nearest_downsample) {
    const std::vector<int64_t> ishape = {1, 1, 4, 4};
    const std::vector<int64_t> oshape = {1, 1, 2, 2};
    const std::vector<float> in_data = {
        1,  2,  3,  4,
        5,  6,  7,  8,
        9, 10, 11, 12,
       13, 14, 15, 16
    };

    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {0, 2, 2};

    run_resize_roundtrip(ishape, oshape, in_data, attrs, [](const TensorView& result) {
        const float* r = result.ptr<float>();
        // scale=2.0, dst 0->src 0, dst 1->src 2
        NNOPS_EXPECT_NEAR(r[0], 1.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[1], 3.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[2], 9.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[3], 11.0f, 1e-6f);
    });
}

NNOPS_TEST(resize_2d_nearest_identity) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {0, 8, 8};
    test_nhwc_vs_dense({1, 3, 8, 8}, attrs);
}

// ============================================================
// 2D Linear (bilinear) tests
// ============================================================

NNOPS_TEST(resize_2d_linear_align_corners_corners_exact) {
    const std::vector<int64_t> ishape = {1, 1, 2, 2};
    const std::vector<int64_t> oshape = {1, 1, 4, 4};
    const std::vector<float> in_data = {1, 2, 3, 4};

    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::AlignCorners;
    attrs.output_size = {0, 4, 4};

    run_resize_roundtrip(ishape, oshape, in_data, attrs, [](const TensorView& result) {
        const float* r = result.ptr<float>();
        NNOPS_EXPECT_NEAR(r[0],  1.0f, 1e-5f);
        NNOPS_EXPECT_NEAR(r[3],  2.0f, 1e-5f);
        NNOPS_EXPECT_NEAR(r[12], 3.0f, 1e-5f);
        NNOPS_EXPECT_NEAR(r[15], 4.0f, 1e-5f);
        for (int64_t i = 0; i < result.numel(); ++i) {
            NNOPS_EXPECT_TRUE(!std::isnan(r[i]));
            NNOPS_EXPECT_TRUE(!std::isinf(r[i]));
        }
    });
}

NNOPS_TEST(resize_2d_linear_half_pixel_border) {
    // A 4x upsampling whose first output columns map to negative source
    // coordinates. The reference (and onnxruntime) clamps each tap's index
    // after the floor, so columns 0-1 replicate the edge sample; the weight is
    // still the raw fraction, so the first interior column interpolates.
    const std::vector<int64_t> ishape = {1, 1, 1, 2};
    const std::vector<int64_t> oshape = {1, 1, 1, 8};
    const std::vector<float> in_data = {10.0f, 20.0f};

    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 1, 8};

    run_resize_roundtrip(ishape, oshape, in_data, attrs, [](const TensorView& result) {
        const float* r = result.ptr<float>();
        // src = (w + 0.5) / 4 - 0.5
        NNOPS_EXPECT_NEAR(r[0], 10.0f, 1e-5f);   // src -0.375: both taps -> 0
        NNOPS_EXPECT_NEAR(r[1], 10.0f, 1e-5f);   // src -0.125: both taps -> 0
        NNOPS_EXPECT_NEAR(r[2], 11.25f, 1e-5f);  // src  0.125
        NNOPS_EXPECT_NEAR(r[3], 13.75f, 1e-5f);  // src  0.375
        NNOPS_EXPECT_NEAR(r[4], 16.25f, 1e-5f);  // src  0.625
        NNOPS_EXPECT_NEAR(r[5], 18.75f, 1e-5f);  // src  0.875
        NNOPS_EXPECT_NEAR(r[6], 20.0f, 1e-5f);   // src  1.125: both taps -> 1
        NNOPS_EXPECT_NEAR(r[7], 20.0f, 1e-5f);   // src  1.375: both taps -> 1
    });
}

NNOPS_TEST(resize_2d_linear_identity) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {0, 4, 4};
    test_nhwc_vs_dense({1, 1, 4, 4}, attrs);
}

NNOPS_TEST(resize_2d_linear_upsample_no_nan) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 20, 20};
    test_nhwc_vs_dense({1, 2, 8, 8}, attrs);
}

// ============================================================
// 2D Cubic (bicubic) tests
// ============================================================

NNOPS_TEST(resize_2d_cubic_identity) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Cubic;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 8, 8};
    test_nhwc_vs_dense({1, 3, 8, 8}, attrs);
}

NNOPS_TEST(resize_2d_cubic_upsample) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Cubic;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 20, 20};
    test_nhwc_vs_dense({1, 2, 8, 8}, attrs);
}

NNOPS_TEST(resize_2d_cubic_downsample) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Cubic;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 5, 7};
    test_nhwc_vs_dense({1, 3, 11, 13}, attrs);
}

NNOPS_TEST(resize_2d_cubic_align_corners) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Cubic;
    attrs.coord_mode = CoordinateTransformMode::AlignCorners;
    attrs.output_size = {0, 12, 12};
    test_nhwc_vs_dense({1, 2, 6, 6}, attrs);
}

NNOPS_TEST(resize_2d_cubic_partial_channels) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Cubic;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 16, 16};
    test_nhwc_vs_dense({1, 5, 8, 8}, attrs);
}

NNOPS_TEST(resize_2d_cubic_add_to) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Cubic;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 8, 8};
    attrs.add_to = true;
    test_nhwc_vs_dense({1, 3, 4, 4}, attrs);
}

NNOPS_TEST(resize_2d_cubic_coeff_half) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Cubic;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 20, 20};
    attrs.cubic_coeff_a = -0.5f;  // PIL's BICUBIC
    test_nhwc_vs_dense({1, 3, 10, 10}, attrs);
}

NNOPS_TEST(resize_2d_cubic_constant_preserved) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Cubic;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 6, 6};
    run_resize_roundtrip({1, 1, 3, 3}, {1, 1, 6, 6},
                         std::vector<float>(9, 7.0f), attrs,
                         [](const TensorView& result) {
        const float* r = result.ptr<float>();
        for (int64_t i = 0; i < result.numel(); ++i) {
            NNOPS_EXPECT_NEAR(r[i], 7.0f, 1e-5f);
        }
    });
}

NNOPS_TEST(resize_2d_cubic_ramp_hand_verified) {
    // 4x4, every row the horizontal ramp {0,1,2,3}, upsampled half-pixel to
    // 8x8: src = o/2 - 0.25. The a = -0.75 kernel is not first-order
    // reproducing (only a = -0.5 is), so the values below come from the Keys
    // weights; the edges also fold their outside taps into the border pixel.
    const std::vector<float> in_data = {
        0, 1, 2, 3,
        0, 1, 2, 3,
        0, 1, 2, 3,
        0, 1, 2, 3,
    };

    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Cubic;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 8, 8};

    run_resize_roundtrip({1, 1, 4, 4}, {1, 1, 8, 8}, in_data, attrs,
                         [](const TensorView& result) {
        const float* r = result.ptr<float>();
        // Interior, src 1.25: w = {-0.10546875, 0.87890625, 0.26171875,
        // -0.03515625} over p = {0,1,2,3}; src 1.75 mirrors it.
        NNOPS_EXPECT_NEAR(r[3], 1.296875f, 1e-5f);
        NNOPS_EXPECT_NEAR(r[4], 1.703125f, 1e-5f);
        // Left edge (src -0.25): (w0+w1+w2)*p0 + w3*p1.
        NNOPS_EXPECT_NEAR(r[0], -0.10546875f, 1e-5f);
        // Right edge (src 3.25): w0*p2 + (w1+w2+w3)*p3.
        NNOPS_EXPECT_NEAR(r[7], 3.10546875f, 1e-5f);
    });
}

NNOPS_TEST(resize_2d_cubic_ramp_interior_2d) {
    // v[r][c] = 3r + 2c + 5, and a = -0.5 (Catmull-Rom) reproduces a linear
    // ramp, so output coords whose four taps all land inside are exact.
    std::vector<float> in_data(36);
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 6; ++c) {
            in_data[static_cast<size_t>(r * 6 + c)] = 3.0f * r + 2.0f * c + 5.0f;
        }
    }

    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Cubic;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 12, 12};
    attrs.cubic_coeff_a = -0.5f;

    run_resize_roundtrip({1, 1, 6, 6}, {1, 1, 12, 12}, in_data, attrs,
                         [](const TensorView& result) {
        const float* r = result.ptr<float>();
        const auto value = [](int oh, int ow) {
            const float sh = 0.5f * oh - 0.25f;
            const float sw = 0.5f * ow - 0.25f;
            return 3.0f * sh + 2.0f * sw + 5.0f;
        };
        for (int oh = 3; oh <= 8; ++oh) {
            for (int ow = 3; ow <= 8; ++ow) {
                NNOPS_EXPECT_NEAR(r[oh * 12 + ow], value(oh, ow), 1e-4f);
            }
        }
    });
}

NNOPS_TEST(resize_3d_cubic_unsupported) {
    std::vector<float> in(8, 1.0f);
    const int64_t ishape[] = {1, 1, 2, 2, 2};
    TensorView x(ishape, DataType::f32, in.data(), TensorLayout::NDHWC);

    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Cubic;
    attrs.output_size = {4, 4, 4};

    auto d = x.desc();
    const TensorDesc da[] = {d};
    auto descs = resize_desc(attrs, da);
    std::vector<float> out(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out.data());
    const TensorView ins[] = {x};
    NNOPS_EXPECT_EQ(resize_run(attrs, y, ins), Status::unsupported);
}

// ============================================================
// 3D Nearest-neighbor tests
// ============================================================

NNOPS_TEST(resize_3d_nearest_basic) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {4, 4, 4};
    test_nhwc_vs_dense({1, 1, 2, 2, 2}, attrs);
}

NNOPS_TEST(resize_3d_nearest_identity) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {4, 4, 4};
    test_nhwc_vs_dense({1, 2, 4, 4, 4}, attrs);
}

// ============================================================
// 3D Linear (trilinear) tests
// ============================================================

NNOPS_TEST(resize_3d_linear_basic) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {8, 12, 12};
    test_nhwc_vs_dense({1, 1, 4, 6, 6}, attrs);
}

NNOPS_TEST(resize_3d_linear_identity) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {4, 4, 4};
    test_nhwc_vs_dense({1, 2, 4, 4, 4}, attrs);
}

// ============================================================
// Random stress tests (multi-channel, partial C8)
// ============================================================

NNOPS_TEST(resize_2d_multichannel) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 16, 16};
    test_nhwc_vs_dense({2, 3, 32, 32}, attrs);
}

NNOPS_TEST(resize_3d_multichannel) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {4, 8, 8};
    test_nhwc_vs_dense({1, 3, 8, 16, 16}, attrs);
}

NNOPS_TEST(resize_add_to) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {0, 8, 8};
    attrs.add_to = true;
    test_nhwc_vs_dense({1, 1, 4, 4}, attrs);
}

NNOPS_TEST(resize_2d_linear_half_pixel) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 16, 16};
    test_nhwc_vs_dense({1, 1, 8, 8}, attrs);
}

// ============================================================
// Partial C8 tests (zero-padded)
// ============================================================

NNOPS_TEST(resize_partial_channels_nearest) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {0, 16, 16};
    test_nhwc_vs_dense({1, 5, 8, 8}, attrs);
}

NNOPS_TEST(resize_partial_channels_linear) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 16, 16};
    test_nhwc_vs_dense({1, 3, 8, 8}, attrs);
}

NNOPS_TEST(resize_single_channel) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 12, 12};
    test_nhwc_vs_dense({1, 1, 4, 4}, attrs);
}

NNOPS_TEST(resize_multi_channel_nearest) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {0, 8, 8};
    test_nhwc_vs_dense({2, 17, 16, 16}, attrs);
}

// ============================================================
// Crop + resize tests
// ============================================================

NNOPS_TEST(resize_2d_crop_nearest_upsample) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {0, 8, 8};
    attrs.crop_start = {0, 2, 2};
    attrs.crop_end   = {0, 6, 6};
    test_nhwc_vs_dense({1, 3, 8, 8}, attrs);
}

NNOPS_TEST(resize_2d_crop_nearest_downsample) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {0, 4, 4};
    attrs.crop_start = {0, 4, 4};
    attrs.crop_end   = {0, 12, 12};
    test_nhwc_vs_dense({1, 3, 16, 16}, attrs);
}

NNOPS_TEST(resize_2d_crop_bilinear_upsample) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 12, 12};
    attrs.crop_start = {0, 3, 3};
    attrs.crop_end   = {0, 7, 7};
    test_nhwc_vs_dense({1, 3, 10, 10}, attrs);
}

NNOPS_TEST(resize_2d_crop_bilinear_align_corners) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::AlignCorners;
    attrs.output_size = {0, 8, 8};
    attrs.crop_start = {0, 1, 1};
    attrs.crop_end   = {0, 5, 5};
    test_nhwc_vs_dense({1, 1, 6, 6}, attrs);
}

NNOPS_TEST(resize_2d_crop_full_image) {
    // Crop equals full image — should produce same result as no-crop
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 16, 16};
    attrs.crop_start = {0, 0, 0};
    attrs.crop_end   = {0, 8, 8};
    test_nhwc_vs_dense({1, 3, 8, 8}, attrs);
}

NNOPS_TEST(resize_2d_crop_single_pixel_output) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 1, 1};
    attrs.crop_start = {0, 3, 5};
    attrs.crop_end   = {0, 5, 7};
    test_nhwc_vs_dense({1, 3, 8, 12}, attrs);
}

NNOPS_TEST(resize_2d_crop_asymmetric_edge) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {0, 8, 8};
    attrs.crop_start = {0, 0, 0};
    attrs.crop_end   = {0, 6, 6};
    test_nhwc_vs_dense({1, 3, 10, 10}, attrs);
}

NNOPS_TEST(resize_2d_crop_bottom_right_corner) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 8, 8};
    attrs.crop_start = {0, 6, 6};
    attrs.crop_end   = {0, 12, 12};
    test_nhwc_vs_dense({1, 3, 12, 12}, attrs);
}

NNOPS_TEST(resize_2d_crop_multichannel) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 8, 8};
    attrs.crop_start = {0, 4, 4};
    attrs.crop_end   = {0, 12, 12};
    test_nhwc_vs_dense({2, 7, 16, 16}, attrs);
}

NNOPS_TEST(resize_2d_crop_partial_channels) {
    // 3 channels -> one zero-padded C8 block.
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {0, 16, 16};
    attrs.crop_start = {0, 2, 2};
    attrs.crop_end   = {0, 10, 10};
    test_nhwc_vs_dense({1, 3, 12, 12}, attrs);
}

NNOPS_TEST(resize_2d_crop_add_to) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {0, 8, 8};
    attrs.add_to = true;
    attrs.crop_start = {0, 3, 3};
    attrs.crop_end   = {0, 9, 9};
    test_nhwc_vs_dense({1, 3, 12, 12}, attrs);
}

// ============================================================
// 3D crop + resize tests
// ============================================================

NNOPS_TEST(resize_3d_crop_nearest) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {4, 4, 4};
    attrs.crop_start = {1, 2, 2};
    attrs.crop_end   = {3, 6, 6};
    test_nhwc_vs_dense({1, 3, 4, 8, 8}, attrs);
}

NNOPS_TEST(resize_3d_crop_trilinear) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {4, 6, 6};
    attrs.crop_start = {2, 2, 2};
    attrs.crop_end   = {6, 10, 10};
    test_nhwc_vs_dense({1, 3, 8, 12, 12}, attrs);
}

NNOPS_TEST(resize_3d_crop_full_volume) {
    // Crop equals entire 3D volume — same as no-crop
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::HalfPixel;
    attrs.output_size = {4, 8, 8};
    attrs.crop_start = {0, 0, 0};
    attrs.crop_end   = {4, 8, 8};
    test_nhwc_vs_dense({1, 1, 4, 8, 8}, attrs);
}

NNOPS_TEST(resize_3d_crop_partial_channels) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {4, 8, 8};
    attrs.crop_start = {1, 2, 2};
    attrs.crop_end   = {5, 10, 10};
    test_nhwc_vs_dense({1, 5, 6, 12, 12}, attrs);
}

NNOPS_TEST(resize_3d_crop_align_corners) {
    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::AlignCorners;
    attrs.output_size = {4, 6, 6};
    attrs.crop_start = {1, 1, 1};
    attrs.crop_end   = {5, 7, 7};
    test_nhwc_vs_dense({1, 2, 6, 8, 8}, attrs);
}

// ============================================================
// Hand-verified crop + resize: known input → known output
// ============================================================

NNOPS_TEST(resize_2d_crop_nearest_hand_verified) {
    // 1x1x4x4 input:
    //   1   2   3   4
    //   5   6   7   8
    //   9  10  11  12
    //  13  14  15  16
    //
    // Crop [1:3, 1:3) = {6,7; 10,11}, nearest-upsample Asymmetric to 4x4.
    //
    // scale = 2/4 = 0.5.  Asymmetric: src = dst * scale.
    //   dst=0 → src=0.0 → 0
    //   dst=1 → src=0.5 → 0  (round_prefer_floor: ties go down)
    //   dst=2 → src=1.0 → 1
    //   dst=3 → src=1.5 → 1  (ties go down)
    //
    // Expected output (4x4):
    //   6   6   7   7
    //   6   6   7   7
    //  10  10  11  11
    //  10  10  11  11
    const std::vector<int64_t> ishape = {1, 1, 4, 4};
    const std::vector<float> in_data = {
        1,  2,  3,  4,
        5,  6,  7,  8,
        9, 10, 11, 12,
       13, 14, 15, 16
    };

    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {0, 4, 4};
    attrs.crop_start = {0, 1, 1};
    attrs.crop_end   = {0, 3, 3};

    run_resize_roundtrip(ishape, {1, 1, 4, 4}, in_data, attrs, [](const TensorView& result) {
        const float* r = result.ptr<float>();
        NNOPS_EXPECT_NEAR(r[0],  6.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[1],  6.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[2],  7.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[3],  7.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[4],  6.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[5],  6.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[6],  7.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[7],  7.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[8], 10.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[9], 10.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[10], 11.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[11], 11.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[12], 10.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[13], 10.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[14], 11.0f, 1e-6f);
        NNOPS_EXPECT_NEAR(r[15], 11.0f, 1e-6f);
    });
}

NNOPS_TEST(resize_2d_crop_nearest_round_prefer_ceil) {
    // The same crop with ties rounded up: {0, 0.5, 1, 1.5} → {0, 1, 1, 1}.
    const std::vector<int64_t> ishape = {1, 1, 4, 4};
    const std::vector<float> in_data = {
        1,  2,  3,  4,
        5,  6,  7,  8,
        9, 10, 11, 12,
       13, 14, 15, 16
    };

    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Nearest;
    attrs.nearest_mode = NearestMode::RoundPreferCeil;
    attrs.coord_mode = CoordinateTransformMode::Asymmetric;
    attrs.output_size = {0, 4, 4};
    attrs.crop_start = {0, 1, 1};
    attrs.crop_end   = {0, 3, 3};

    run_resize_roundtrip(ishape, {1, 1, 4, 4}, in_data, attrs, [](const TensorView& result) {
        const float* r = result.ptr<float>();
        const float want[16] = {6, 7, 7, 7, 10, 11, 11, 11, 10, 11, 11, 11, 10, 11, 11, 11};
        for (int i = 0; i < 16; ++i) {
            NNOPS_EXPECT_NEAR(r[i], want[i], 1e-6f);
        }
    });
}

// The four nearest modes on one geometry whose source coordinates include both
// a .5 tie (x=1.5) and non-tie fractions (0.7, 2.3, 3.1).
NNOPS_TEST(resize_2d_nearest_modes) {
    const std::vector<int64_t> ishape = {1, 1, 1, 4};
    const std::vector<int64_t> oshape = {1, 1, 1, 5};
    const std::vector<float> in_data = {10, 20, 30, 40};

    // HalfPixel over 4→5: src = (o + 0.5)·0.8 - 0.5 = -0.1, 0.7, 1.5, 2.3, 3.1.
    struct Case {
        NearestMode mode;
        float want[5];
    };
    const Case cases[] = {
        {NearestMode::Floor,            {10, 10, 20, 30, 40}},
        {NearestMode::Ceil,             {10, 20, 30, 40, 40}},
        {NearestMode::RoundPreferFloor, {10, 20, 20, 30, 40}},
        {NearestMode::RoundPreferCeil,  {10, 20, 30, 30, 40}},
    };
    for (const Case& c : cases) {
        ResizeAttributes attrs;
        attrs.mode = ResizeMode::Nearest;
        attrs.nearest_mode = c.mode;
        attrs.coord_mode = CoordinateTransformMode::HalfPixel;
        attrs.output_size = {0, 1, 5};
        run_resize_roundtrip(ishape, oshape, in_data, attrs, [&](const TensorView& result) {
            const float* r = result.ptr<float>();
            for (int i = 0; i < 5; ++i) {
                NNOPS_EXPECT_NEAR(r[i], c.want[i], 1e-6f);
            }
        });
    }
}

NNOPS_TEST(resize_2d_crop_bilinear_hand_verified) {
    // 1x1x3x3 input:
    //   1  2  3
    //   4  5  6
    //   7  8  9
    //
    // Crop [0:2, 0:2) = {1,2; 4,5}, bilinear-upsample AlignCorners to 3x3
    // src_h = dst * (2-1)/(3-1) = dst * 0.5
    // dst_h=0 -> src_h=0.0 (row 0, col 0), dst_h=2 -> src_h=1.0 (row 1, col 1)
    // dst_h=1 -> src_h=0.5 (interpolate row 0/1)
    const std::vector<int64_t> ishape = {1, 1, 3, 3};
    const std::vector<float> in_data = {
        1, 2, 3,
        4, 5, 6,
        7, 8, 9
    };

    ResizeAttributes attrs;
    attrs.mode = ResizeMode::Linear;
    attrs.coord_mode = CoordinateTransformMode::AlignCorners;
    attrs.output_size = {0, 3, 3};
    attrs.crop_start = {0, 0, 0};
    attrs.crop_end   = {0, 2, 2};

    run_resize_roundtrip(ishape, {1, 1, 3, 3}, in_data, attrs, [](const TensorView& result) {
        const float* r = result.ptr<float>();
        NNOPS_EXPECT_NEAR(r[0], 1.0f, 1e-5f);  // (0,0): v00=1
        NNOPS_EXPECT_NEAR(r[1], 1.5f, 1e-5f);  // (0,1): h=0,w=0.5 → 0.5*1+0.5*2=1.5
        NNOPS_EXPECT_NEAR(r[2], 2.0f, 1e-5f);  // (0,2): v01=2
        NNOPS_EXPECT_NEAR(r[3], 2.5f, 1e-5f);  // (1,0): h=0.5,w=0 → 0.5*1+0.5*4=2.5
        NNOPS_EXPECT_NEAR(r[4], 3.0f, 1e-5f);  // (1,1): center interp of all 4
        NNOPS_EXPECT_NEAR(r[5], 3.5f, 1e-5f);  // (1,2): h=0.5,w=1 → 0.5*2+0.5*5=3.5
        NNOPS_EXPECT_NEAR(r[6], 4.0f, 1e-5f);  // (2,0): v10=4
        NNOPS_EXPECT_NEAR(r[7], 4.5f, 1e-5f);  // (2,1): h=1,w=0.5 → 0.5*4+0.5*5=4.5
        NNOPS_EXPECT_NEAR(r[8], 5.0f, 1e-5f);  // (2,2): v11=5
        for (int64_t i = 0; i < result.numel(); ++i) {
            NNOPS_EXPECT_TRUE(!std::isnan(r[i]));
            NNOPS_EXPECT_TRUE(!std::isinf(r[i]));
        }
    });
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_resize {

using namespace nnops;
using namespace nnops::test;

namespace {

struct RszCase {
    int64_t n = 1, c = 8;
    int64_t ih = 14, iw = 14;
    int64_t id = 1;
    int64_t oh = 28, ow = 28;
    int64_t od = 1;
    bool three_d = false;
    ResizeMode mode = ResizeMode::Nearest;
    CoordinateTransformMode coord = CoordinateTransformMode::HalfPixel;
    float cubic_a = -0.75f;
    bool add_to = false;
    // crop_start / crop_end on {D, H, W}; 0 leaves an axis uncropped.
    int64_t crop_start[3] = {0, 0, 0};
    int64_t crop_end[3] = {0, 0, 0};
    DataType dtype = DataType::f32;
};

void run_case(const RszCase& c, const char* what)
{
    ResizeAttributes attrs;
    attrs.mode = c.mode;
    attrs.coord_mode = c.coord;
    attrs.cubic_coeff_a = c.cubic_a;
    attrs.add_to = c.add_to;
    attrs.output_size = {c.od, c.oh, c.ow};
    for (int i = 0; i < 3; ++i) {
        attrs.crop_start[static_cast<size_t>(i)] = c.crop_start[i];
        attrs.crop_end[static_cast<size_t>(i)] = c.crop_end[i];
    }

    const TensorLayout layout =
        c.three_d ? TensorLayout::NDHWC : TensorLayout::NHWC;

    // NHWC/NDHWC dims are the storage order: [N, (D,) H, W, C].
    std::vector<int64_t> in_shape = c.three_d
        ? std::vector<int64_t>{c.n, c.id, c.ih, c.iw, c.c}
        : std::vector<int64_t>{c.n, c.ih, c.iw, c.c};
    HostTensor act = make_host_random(in_shape, c.dtype, false, 23, -0.5f, 0.5f,
                                      layout);

    std::vector<TensorDesc> descs = {act.view.desc()};
    const std::vector<TensorDesc> outs = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return resize_output_desc(at, d, o); }, descs);
    NNOPS_EXPECT_TRUE(!outs.empty());
    const TensorDesc od = outs.front();

    const auto seed = [&](uint64_t s) {
        return c.add_to ? make_host_random(od.dims, od.dtype, false, s, 0.0f, 0.5f,
                                           layout)
                        : make_host_zeroed(od.dims, od.dtype, false, layout);
    };
    HostTensor out_ref = seed(37);
    HostTensor out_dev = seed(37);

    std::vector<TensorView> cpu_ins = {act.view};
    cpu_run_fn([attrs](TensorView& o, std::span<const TensorView> i,
                       const ComputeContext& ctx) { return resize(attrs, o, i[0], ctx); },
               out_ref.view, cpu_ins);

    DeviceTensor dact = to_device(act);
    std::vector<TensorView> dev_ins = {dact.view};
    DeviceTensor dout = alloc_like(out_dev.view, out_dev);
    cuda_run_fn([attrs](TensorView& o, std::span<const TensorView> i,
                        const ComputeContext& ctx) { return resize(attrs, o, i[0], ctx); },
                dout.view, dev_ins);
    from_device(dout, out_dev);

    const float tol_abs = c.dtype == DataType::f16 ? kF16AccumTol
                                                   : (c.mode == ResizeMode::Cubic
                                                          ? 1e-3f : 1e-4f);
    const float tol_rel = c.dtype == DataType::f16 ? 2e-2f : 1e-4f;
    expect_same(out_dev, out_ref, tol_abs, tol_rel, what);
}

}  // namespace

// ============================================================
// NHWC: the channel lane, and the scalar script below it
// ============================================================

NNOPS_TEST(cuda_resize) {
    {
        RszCase c;   // C = 32: two 16 B lanes, the vector path
        c.c = 32; c.ih = 13; c.iw = 17;
        c.oh = 26; c.ow = 34;
        run_case(c, "cuda_resize");
    }
    {
        RszCase c;   // C = 3: the pixel-per-thread script
        c.c = 3; c.mode = ResizeMode::Linear;
        c.ih = 15; c.iw = 15; c.oh = 31; c.ow = 31;
        run_case(c, "cuda_resize");
    }
    {
        RszCase c;   // C = 64, cubic
        c.c = 64; c.mode = ResizeMode::Cubic;
        c.ih = 10; c.iw = 10; c.oh = 25; c.ow = 25;
        run_case(c, "cuda_resize");
    }
    {
        RszCase c;   // f16, C = 64: eight lanes of eight
        c.c = 64; c.dtype = DataType::f16;
        c.mode = ResizeMode::Linear; c.ih = 9; c.iw = 9; c.oh = 19; c.ow = 19;
        run_case(c, "cuda_resize");
    }
    {
        RszCase c;   // a channel count that is not a lane multiple
        c.c = 20; c.ih = 7; c.iw = 7; c.oh = 15; c.ow = 15;
        run_case(c, "cuda_resize");
    }
}

// ============================================================
// Rank 5, add_to, crop
// ============================================================

NNOPS_TEST(cuda_resize_3d) {
    RszCase c;   // trilinear
    c.three_d = true; c.c = 32;
    c.id = 3; c.ih = 5; c.iw = 5; c.od = 6; c.oh = 9; c.ow = 9;
    c.mode = ResizeMode::Linear;
    run_case(c, "cuda_resize_3d");
}

NNOPS_TEST(cuda_resize_linear_half_pixel_border) {
    // Half-pixel upsampling puts the first output taps at negative source
    // coordinates; the CPU (and ONNX) clamp each tap after the floor, so the
    // border replicates the edge sample. This case is what pins the CUDA tap
    // walk to it.
    RszCase c;
    c.c = 32; c.mode = ResizeMode::Linear;
    c.ih = 2; c.iw = 2; c.oh = 8; c.ow = 8;
    run_case(c, "cuda_resize_linear_half_pixel_border");
}

NNOPS_TEST(cuda_resize_add_to) {
    RszCase c;
    c.add_to = true;     c.c = 32;
    c.mode = ResizeMode::Linear;
    c.ih = 12; c.iw = 12; c.oh = 20; c.ow = 20;
    run_case(c, "cuda_resize_add_to");
}

NNOPS_TEST(cuda_resize_crop) {
    RszCase c;   // crop, linear
    c.c = 32; c.mode = ResizeMode::Linear;
    c.ih = 16; c.iw = 16; c.oh = 24; c.ow = 24;
    c.crop_start[1] = 1; c.crop_end[1] = 13;
    c.crop_start[2] = 2; c.crop_end[2] = 15;
    run_case(c, "cuda_resize_crop");
}
}  // namespace cuda_merged_merged_resize
#endif  // NNOPS_HAS_CUDA
