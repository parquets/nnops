/// @file test_grid_sample.cpp
/// @brief GridSample tests on NHWC activations.
///
/// The CPU cases run the free function end-to-end on an NHWC input:
///   dense -> NHWC view -> GridSample -> dense copy
/// and check the dense-order result against known values where the sample
/// position is predictable, else only finiteness. The grid stays dense. The
/// CUDA cases at the end compare against the CPU route on the same NHWC
/// inputs. Covers bilinear/nearest, zeros/border/reflection padding,
/// align_corners, add_to (residual onto a pre-filled output), batch, 3D, and
/// an odd C.

#include "nnops/ops/grid_sample.hpp"
#include "common/test_harness.hpp"
#include "common/random_tensor.hpp"
#include "common/compare.hpp"
#include "common/test_helpers.hpp"
#include "common/channel_last.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <vector>
#include "nnops/nnops.hpp"
#include "nnops/ops/cast.hpp"   // not in the umbrella header
#include "nnops/ops/cumsum.hpp" // ditto
#include "nnops/ops/reduce.hpp"
#include "nnops/ops/softmax.hpp"
#include "nnops/ops/topk.hpp"
#include "nnops/ops/pool1d.hpp" // not in the umbrella header
#include "common/cuda_test_helper.hpp"
#include <cstring>
#include <stdexcept>
#include <string>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_general_helpers.hpp"

using namespace nnops;

namespace {

/// The two calls every case makes: the descriptor query, then the run
/// keeps the one-element list the test bodies index.
std::vector<TensorDesc> grid_sample_desc(const GridSampleAttributes& attrs,
                                         std::span<const TensorDesc> inputs)
{
    TensorDesc out;
    if (!is_ok(grid_sample_output_desc(attrs, inputs, out))) {
        return {};
    }
    return {out};
}

Status grid_sample_run(const GridSampleAttributes& attrs, TensorView& out,
                       std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return grid_sample(attrs, out, inputs[0], inputs[1], ctx);
}

Status grid_sample_run(const GridSampleAttributes& attrs, std::span<TensorView> outs,
                       std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return grid_sample(attrs, outs[0], inputs[0], inputs[1], ctx);
}

}  // namespace

namespace {

/// Dense [N, C, spatial...] dims → channel-last [N, spatial..., C].
std::vector<int64_t> cl_dims_of(const TensorView& cf)
{
    const int64_t rank = cf.rank();
    std::vector<int64_t> d(static_cast<size_t>(rank));
    d[0] = cf.shape(0);
    for (int64_t i = 2; i < rank; ++i) { d[static_cast<size_t>(i - 1)] = cf.shape(i); }
    d[static_cast<size_t>(rank - 1)] = cf.shape(1);
    return d;
}

/// Channel-last [N, spatial..., C] dims → dense [N, C, spatial...].
std::vector<int64_t> dense_dims_of(const TensorView& cl)
{
    const int64_t rank = cl.rank();
    std::vector<int64_t> d(static_cast<size_t>(rank));
    d[0] = cl.shape(0);
    d[1] = cl.shape(rank - 1);
    for (int64_t i = 1; i + 1 < rank; ++i) { d[static_cast<size_t>(i + 1)] = cl.shape(i); }
    return d;
}

/// Pixel-major reorder of a dense view.
std::vector<float> to_channel_last_data(const TensorView& cf)
{
    const int64_t N = cf.shape(0);
    const int64_t C = cf.shape(1);
    const int64_t S = cf.numel() / (N * C);
    return test::to_channel_last(
        std::span<const float>(cf.ptr<float>(), static_cast<size_t>(cf.numel())),
        N, C, S);
}

/// Logical [N,C,S] copy of an NHWC view.
std::vector<float> to_channel_first_data(const TensorView& cl)
{
    const int64_t N = cl.shape(0);
    const int64_t C = cl.shape(cl.rank() - 1);
    const int64_t S = cl.numel() / (N * C);
    return test::to_channel_first(
        std::span<const float>(cl.ptr<float>(), static_cast<size_t>(cl.numel())),
        N, C, S);
}

}  // namespace

// ============================================================
// 2D Bilinear tests
// ============================================================

NNOPS_TEST(grid_sample_2d_bilinear_identity) {
    const int64_t ishape[] = {1, 1, 2, 2};
    const int64_t oshape[] = {1, 1, 2, 2};
    const int64_t gshape[] = {1, 2, 2, 2};

    float in_data[4] = {1, 2, 3, 4};
    float grid_data[8] = {
        -0.5f, -0.5f,
        -0.5f,  0.5f,
         0.5f, -0.5f,
         0.5f,  0.5f,
    };

    TensorView in_channel_first(ishape, DataType::f32, in_data, TensorLayout::Dense);
    TensorView grid(gshape, DataType::f32, grid_data, TensorLayout::Dense);

    {
        std::vector<float> cl_buf = to_channel_last_data(in_channel_first);
        const std::vector<int64_t> in_cl_dims = cl_dims_of(in_channel_first);
        TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(),
                         TensorLayout::NHWC);

        auto d_in = in_cl.desc();
        auto d_grid = grid.desc();
        const TensorDesc gs_in_arr[] = {d_in, d_grid};
        auto gs_descs = grid_sample_desc({}, gs_in_arr);
        NNOPS_EXPECT_EQ(gs_descs[0].rank, 4);
        NNOPS_EXPECT_EQ(gs_descs[0].layout, TensorLayout::NHWC);
        NNOPS_EXPECT_EQ(gs_descs[0].dtype, DataType::f32);

        std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
        TensorView out_cl(
            std::span<const int64_t>(gs_descs[0].dims.data(),
                                     static_cast<size_t>(gs_descs[0].rank)),
            DataType::f32, gs_buf.data(), gs_descs[0].layout);
        const TensorView gs_ins[] = {in_cl, grid};
        grid_sample_run({}, out_cl, gs_ins);

        std::vector<float> res_buf = to_channel_first_data(out_cl);
        const std::vector<int64_t> res_channel_first_dims = dense_dims_of(out_cl);
        TensorView res_channel_first(res_channel_first_dims, DataType::f32, res_buf.data(),
                                     TensorLayout::Dense);

        NNOPS_EXPECT_NEAR(res_channel_first.ptr<float>()[0], 1.0f, 1e-5f);
        NNOPS_EXPECT_NEAR(res_channel_first.ptr<float>()[1], 2.0f, 1e-5f);
        NNOPS_EXPECT_NEAR(res_channel_first.ptr<float>()[2], 3.0f, 1e-5f);
        NNOPS_EXPECT_NEAR(res_channel_first.ptr<float>()[3], 4.0f, 1e-5f);
    }
}

NNOPS_TEST(grid_sample_2d_bilinear_align_corners) {
    const int64_t ishape[] = {1, 1, 2, 2};
    const int64_t gshape[] = {1, 4, 4, 2};

    float in_data[4] = {1, 2, 3, 4};

    TensorView in_channel_first(ishape, DataType::f32, in_data, TensorLayout::Dense);

    std::vector<float> grid_buf(1 * 4 * 4 * 2);
    for (int64_t oh = 0; oh < 4; ++oh) {
        for (int64_t ow = 0; ow < 4; ++ow) {
            float gy = static_cast<float>(oh) / 3.0f * 2.0f - 1.0f;
            float gx = static_cast<float>(ow) / 3.0f * 2.0f - 1.0f;
            grid_buf[(oh * 4 + ow) * 2]     = gy;
            grid_buf[(oh * 4 + ow) * 2 + 1] = gx;
        }
    }
    TensorView grid(gshape, DataType::f32, grid_buf.data(), TensorLayout::Dense);

    {
        std::vector<float> cl_buf = to_channel_last_data(in_channel_first);
        const std::vector<int64_t> in_cl_dims = cl_dims_of(in_channel_first);
        TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(),
                         TensorLayout::NHWC);

        GridSampleAttributes attrs;
        attrs.align_corners = true;
        auto d_in = in_cl.desc();
        auto d_grid = grid.desc();
        const TensorDesc gs_in_arr[] = {d_in, d_grid};
        auto gs_descs = grid_sample_desc(attrs, gs_in_arr);
        NNOPS_EXPECT_EQ(gs_descs[0].rank, 4);
        NNOPS_EXPECT_EQ(gs_descs[0].layout, TensorLayout::NHWC);
        NNOPS_EXPECT_EQ(gs_descs[0].dtype, DataType::f32);
        // [N, OH, OW, C]
        NNOPS_EXPECT_EQ(gs_descs[0].dims[0], 1);
        NNOPS_EXPECT_EQ(gs_descs[0].dims[1], 4);
        NNOPS_EXPECT_EQ(gs_descs[0].dims[2], 4);
        NNOPS_EXPECT_EQ(gs_descs[0].dims[3], 1);

        std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
        TensorView out_cl(
            std::span<const int64_t>(gs_descs[0].dims.data(),
                                     static_cast<size_t>(gs_descs[0].rank)),
            DataType::f32, gs_buf.data(), gs_descs[0].layout);
        const TensorView gs_ins[] = {in_cl, grid};
        grid_sample_run(attrs, out_cl, gs_ins);

        std::vector<float> res_buf = to_channel_first_data(out_cl);
        const std::vector<int64_t> res_channel_first_dims = dense_dims_of(out_cl);
        TensorView res_channel_first(res_channel_first_dims, DataType::f32, res_buf.data(),
                                     TensorLayout::Dense);

        NNOPS_EXPECT_NEAR(res_channel_first.ptr<float>()[0],  1.0f, 1e-5f);
        NNOPS_EXPECT_NEAR(res_channel_first.ptr<float>()[3],  2.0f, 1e-5f);
        NNOPS_EXPECT_NEAR(res_channel_first.ptr<float>()[12], 3.0f, 1e-5f);
        NNOPS_EXPECT_NEAR(res_channel_first.ptr<float>()[15], 4.0f, 1e-5f);

        for (int64_t i = 0; i < 16; ++i) {
            NNOPS_EXPECT_TRUE(!std::isnan(res_channel_first.ptr<float>()[i]));
            NNOPS_EXPECT_TRUE(!std::isinf(res_channel_first.ptr<float>()[i]));
        }
    }
}

NNOPS_TEST(grid_sample_2d_bilinear_random) {
    auto [in_vec, in_channel_first] = test::make_random_tensor({1, 2, 8, 8});
    const int64_t gshape[] = {1, 6, 6, 2};

    std::vector<float> grid_buf(1 * 6 * 6 * 2);
    for (size_t i = 0; i < grid_buf.size(); ++i) {
        grid_buf[i] = static_cast<float>(rand()) / static_cast<float>(RAND_MAX) * 2.0f - 1.0f;
    }
    TensorView grid(gshape, DataType::f32, grid_buf.data(), TensorLayout::Dense);

    {
        std::vector<float> cl_buf = to_channel_last_data(in_channel_first);
        const std::vector<int64_t> in_cl_dims = cl_dims_of(in_channel_first);
        TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(),
                         TensorLayout::NHWC);

        auto d_in = in_cl.desc();
        auto d_grid = grid.desc();
        const TensorDesc gs_in_arr[] = {d_in, d_grid};
        auto gs_descs = grid_sample_desc({}, gs_in_arr);
        NNOPS_EXPECT_EQ(gs_descs[0].rank, 4);
        NNOPS_EXPECT_EQ(gs_descs[0].layout, TensorLayout::NHWC);

        std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
        TensorView out_cl(
            std::span<const int64_t>(gs_descs[0].dims.data(),
                                     static_cast<size_t>(gs_descs[0].rank)),
            DataType::f32, gs_buf.data(), gs_descs[0].layout);
        const TensorView gs_ins[] = {in_cl, grid};
        grid_sample_run({}, out_cl, gs_ins);

        std::vector<float> res_buf = to_channel_first_data(out_cl);
        const std::vector<int64_t> res_channel_first_dims = dense_dims_of(out_cl);
        TensorView res_channel_first(res_channel_first_dims, DataType::f32, res_buf.data(),
                                     TensorLayout::Dense);

        for (size_t i = 0; i < 72; ++i) {
            NNOPS_EXPECT_TRUE(!std::isnan(res_channel_first.ptr<float>()[i]));
            NNOPS_EXPECT_TRUE(!std::isinf(res_channel_first.ptr<float>()[i]));
        }
    }
}

// ============================================================
// 2D Nearest-neighbor tests
// ============================================================

NNOPS_TEST(grid_sample_2d_nearest_basic) {
    const int64_t ishape[] = {1, 1, 2, 2};
    const int64_t gshape[] = {1, 2, 2, 2};

    float in_data[4] = {1, 2, 3, 4};
    float grid_data[8] = {
        0.5f, 0.5f, 0.5f, 0.5f,
        0.5f, 0.5f, 0.5f, 0.5f,
    };

    TensorView in_channel_first(ishape, DataType::f32, in_data, TensorLayout::Dense);
    TensorView grid(gshape, DataType::f32, grid_data, TensorLayout::Dense);

    {
        std::vector<float> cl_buf = to_channel_last_data(in_channel_first);
        const std::vector<int64_t> in_cl_dims = cl_dims_of(in_channel_first);
        TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(),
                         TensorLayout::NHWC);

        GridSampleAttributes attrs;
        attrs.mode = GridSampleMode::Nearest;
        auto d_in = in_cl.desc();
        auto d_grid = grid.desc();
        const TensorDesc gs_in_arr[] = {d_in, d_grid};
        auto gs_descs = grid_sample_desc(attrs, gs_in_arr);
        NNOPS_EXPECT_EQ(gs_descs[0].rank, 4);
        NNOPS_EXPECT_EQ(gs_descs[0].layout, TensorLayout::NHWC);

        std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
        TensorView out_cl(
            std::span<const int64_t>(gs_descs[0].dims.data(),
                                     static_cast<size_t>(gs_descs[0].rank)),
            DataType::f32, gs_buf.data(), gs_descs[0].layout);
        const TensorView gs_ins[] = {in_cl, grid};
        grid_sample_run(attrs, out_cl, gs_ins);

        std::vector<float> res_buf = to_channel_first_data(out_cl);
        const std::vector<int64_t> res_channel_first_dims = dense_dims_of(out_cl);
        TensorView res_channel_first(res_channel_first_dims, DataType::f32, res_buf.data(),
                                     TensorLayout::Dense);

        for (int i = 0; i < 4; ++i) {
            NNOPS_EXPECT_NEAR(res_channel_first.ptr<float>()[i], 4.0f, 1e-5f);
        }
    }
}

NNOPS_TEST(grid_sample_2d_nearest_random) {
    auto [in_vec, in_channel_first] = test::make_random_tensor({1, 3, 10, 10});
    const int64_t gshape[] = {1, 5, 5, 2};

    std::vector<float> grid_buf(1 * 5 * 5 * 2);
    for (size_t i = 0; i < grid_buf.size(); ++i) {
        grid_buf[i] = static_cast<float>(rand()) / static_cast<float>(RAND_MAX) * 2.0f - 1.0f;
    }
    TensorView grid(gshape, DataType::f32, grid_buf.data(), TensorLayout::Dense);

    {
        std::vector<float> cl_buf = to_channel_last_data(in_channel_first);
        const std::vector<int64_t> in_cl_dims = cl_dims_of(in_channel_first);
        TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(),
                         TensorLayout::NHWC);

        GridSampleAttributes attrs;
        attrs.mode = GridSampleMode::Nearest;
        auto d_in = in_cl.desc();
        auto d_grid = grid.desc();
        const TensorDesc gs_in_arr[] = {d_in, d_grid};
        auto gs_descs = grid_sample_desc(attrs, gs_in_arr);
        NNOPS_EXPECT_EQ(gs_descs[0].rank, 4);
        NNOPS_EXPECT_EQ(gs_descs[0].layout, TensorLayout::NHWC);

        std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
        TensorView out_cl(
            std::span<const int64_t>(gs_descs[0].dims.data(),
                                     static_cast<size_t>(gs_descs[0].rank)),
            DataType::f32, gs_buf.data(), gs_descs[0].layout);
        const TensorView gs_ins[] = {in_cl, grid};
        grid_sample_run(attrs, out_cl, gs_ins);

        std::vector<float> res_buf = to_channel_first_data(out_cl);
        const std::vector<int64_t> res_channel_first_dims = dense_dims_of(out_cl);
        TensorView res_channel_first(res_channel_first_dims, DataType::f32, res_buf.data(),
                                     TensorLayout::Dense);

        for (size_t i = 0; i < 75; ++i) {
            NNOPS_EXPECT_TRUE(!std::isnan(res_channel_first.ptr<float>()[i]));
            NNOPS_EXPECT_TRUE(!std::isinf(res_channel_first.ptr<float>()[i]));
        }
    }
}

// ============================================================
// Padding mode tests
// ============================================================

NNOPS_TEST(grid_sample_2d_zeros_padding) {
    const int64_t ishape[] = {1, 1, 2, 2};
    const int64_t gshape[] = {1, 2, 2, 2};

    float in_data[4] = {1, 2, 3, 4};
    float grid_data[8] = {
        10.0f, 10.0f, 10.0f, 10.0f,
        10.0f, 10.0f, 10.0f, 10.0f,
    };

    TensorView in_channel_first(ishape, DataType::f32, in_data, TensorLayout::Dense);
    TensorView grid(gshape, DataType::f32, grid_data, TensorLayout::Dense);

    {
        std::vector<float> cl_buf = to_channel_last_data(in_channel_first);
        const std::vector<int64_t> in_cl_dims = cl_dims_of(in_channel_first);
        TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(),
                         TensorLayout::NHWC);

        auto d_in = in_cl.desc();
        auto d_grid = grid.desc();
        const TensorDesc gs_in_arr[] = {d_in, d_grid};
        auto gs_descs = grid_sample_desc({}, gs_in_arr);
        NNOPS_EXPECT_EQ(gs_descs[0].rank, 4);
        NNOPS_EXPECT_EQ(gs_descs[0].layout, TensorLayout::NHWC);

        std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
        TensorView out_cl(
            std::span<const int64_t>(gs_descs[0].dims.data(),
                                     static_cast<size_t>(gs_descs[0].rank)),
            DataType::f32, gs_buf.data(), gs_descs[0].layout);
        const TensorView gs_ins[] = {in_cl, grid};
        grid_sample_run({}, out_cl, gs_ins);

        std::vector<float> res_buf = to_channel_first_data(out_cl);
        const std::vector<int64_t> res_channel_first_dims = dense_dims_of(out_cl);
        TensorView res_channel_first(res_channel_first_dims, DataType::f32, res_buf.data(),
                                     TensorLayout::Dense);

        for (int i = 0; i < 4; ++i) {
            NNOPS_EXPECT_NEAR(res_channel_first.ptr<float>()[i], 0.0f, 1e-5f);
        }
    }
}

NNOPS_TEST(grid_sample_2d_border_padding) {
    const int64_t ishape[] = {1, 1, 2, 2};
    const int64_t gshape[] = {1, 2, 2, 2};

    float in_data[4] = {10, 20, 30, 40};
    float grid_data[8] = {
         0.0f, -10.0f, 0.0f, -10.0f,
         0.0f, -10.0f, 0.0f, -10.0f,
    };

    TensorView in_channel_first(ishape, DataType::f32, in_data, TensorLayout::Dense);
    TensorView grid(gshape, DataType::f32, grid_data, TensorLayout::Dense);

    {
        std::vector<float> cl_buf = to_channel_last_data(in_channel_first);
        const std::vector<int64_t> in_cl_dims = cl_dims_of(in_channel_first);
        TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(),
                         TensorLayout::NHWC);

        GridSampleAttributes attrs;
        attrs.padding_mode = GridSamplePaddingMode::Border;
        auto d_in = in_cl.desc();
        auto d_grid = grid.desc();
        const TensorDesc gs_in_arr[] = {d_in, d_grid};
        auto gs_descs = grid_sample_desc(attrs, gs_in_arr);
        NNOPS_EXPECT_EQ(gs_descs[0].rank, 4);
        NNOPS_EXPECT_EQ(gs_descs[0].layout, TensorLayout::NHWC);
        NNOPS_EXPECT_EQ(gs_descs[0].dtype, DataType::f32);

        std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
        TensorView out_cl(
            std::span<const int64_t>(gs_descs[0].dims.data(),
                                     static_cast<size_t>(gs_descs[0].rank)),
            DataType::f32, gs_buf.data(), gs_descs[0].layout);
        const TensorView gs_ins[] = {in_cl, grid};
        grid_sample_run(attrs, out_cl, gs_ins);

        std::vector<float> res_buf = to_channel_first_data(out_cl);
        const std::vector<int64_t> res_channel_first_dims = dense_dims_of(out_cl);
        TensorView res_channel_first(res_channel_first_dims, DataType::f32, res_buf.data(),
                                     TensorLayout::Dense);

        for (int i = 0; i < 4; ++i) {
            NNOPS_EXPECT_TRUE(!std::isnan(res_channel_first.ptr<float>()[i]));
            NNOPS_EXPECT_TRUE(!std::isinf(res_channel_first.ptr<float>()[i]));
        }
    }
}

NNOPS_TEST(grid_sample_2d_reflection_padding) {
    auto [in_vec, in_channel_first] = test::make_random_tensor({1, 1, 4, 4});
    const int64_t gshape[] = {1, 4, 4, 2};

    std::vector<float> grid_buf(1 * 4 * 4 * 2);
    for (int64_t oh = 0; oh < 4; ++oh) {
        for (int64_t ow = 0; ow < 4; ++ow) {
            float gy = (static_cast<float>(oh) / 3.0f) * 2.4f - 1.2f;
            float gx = (static_cast<float>(ow) / 3.0f) * 2.4f - 1.2f;
            grid_buf[(oh * 4 + ow) * 2]     = gy;
            grid_buf[(oh * 4 + ow) * 2 + 1] = gx;
        }
    }
    TensorView grid(gshape, DataType::f32, grid_buf.data(), TensorLayout::Dense);

    {
        std::vector<float> cl_buf = to_channel_last_data(in_channel_first);
        const std::vector<int64_t> in_cl_dims = cl_dims_of(in_channel_first);
        TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(),
                         TensorLayout::NHWC);

        GridSampleAttributes attrs;
        attrs.padding_mode = GridSamplePaddingMode::Reflection;
        auto d_in = in_cl.desc();
        auto d_grid = grid.desc();
        const TensorDesc gs_in_arr[] = {d_in, d_grid};
        auto gs_descs = grid_sample_desc(attrs, gs_in_arr);
        NNOPS_EXPECT_EQ(gs_descs[0].rank, 4);
        NNOPS_EXPECT_EQ(gs_descs[0].layout, TensorLayout::NHWC);

        std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
        TensorView out_cl(
            std::span<const int64_t>(gs_descs[0].dims.data(),
                                     static_cast<size_t>(gs_descs[0].rank)),
            DataType::f32, gs_buf.data(), gs_descs[0].layout);
        const TensorView gs_ins[] = {in_cl, grid};
        grid_sample_run(attrs, out_cl, gs_ins);

        std::vector<float> res_buf = to_channel_first_data(out_cl);
        const std::vector<int64_t> res_channel_first_dims = dense_dims_of(out_cl);
        TensorView res_channel_first(res_channel_first_dims, DataType::f32, res_buf.data(),
                                     TensorLayout::Dense);

        for (size_t i = 0; i < 16; ++i) {
            NNOPS_EXPECT_TRUE(!std::isnan(res_channel_first.ptr<float>()[i]));
            NNOPS_EXPECT_TRUE(!std::isinf(res_channel_first.ptr<float>()[i]));
        }
    }
}

// ============================================================
// 3D tests
// ============================================================

NNOPS_TEST(grid_sample_3d_bilinear_basic) {
    const int64_t ishape[] = {1, 1, 2, 2, 2};
    const int64_t gshape[] = {1, 2, 2, 2, 3};

    std::vector<float> in_buf(8);
    for (int i = 0; i < 8; ++i) {
        in_buf[i] = static_cast<float>(i + 1);
    }

    TensorView in_ncdhw(ishape, DataType::f32, in_buf.data(), TensorLayout::Dense);

    std::vector<float> grid_buf(1 * 2 * 2 * 2 * 3);
    for (int64_t od = 0; od < 2; ++od) {
        for (int64_t oh = 0; oh < 2; ++oh) {
            for (int64_t ow = 0; ow < 2; ++ow) {
                float gd = (od == 0) ? -0.5f : 0.5f;
                float gh = (oh == 0) ? -0.5f : 0.5f;
                float gw = (ow == 0) ? -0.5f : 0.5f;
                size_t idx = (od * 2 * 2 + oh * 2 + ow) * 3;
                grid_buf[idx]     = gd;
                grid_buf[idx + 1] = gh;
                grid_buf[idx + 2] = gw;
            }
        }
    }
    TensorView grid(gshape, DataType::f32, grid_buf.data(), TensorLayout::Dense);

    {
        std::vector<float> cl_buf = to_channel_last_data(in_ncdhw);
        const std::vector<int64_t> in_cl_dims = cl_dims_of(in_ncdhw);
        TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(),
                         TensorLayout::NDHWC);

        auto d_in = in_cl.desc();
        auto d_grid = grid.desc();
        const TensorDesc gs_in_arr[] = {d_in, d_grid};
        auto gs_descs = grid_sample_desc({}, gs_in_arr);
        NNOPS_EXPECT_EQ(gs_descs[0].rank, 5);
        NNOPS_EXPECT_EQ(gs_descs[0].layout, TensorLayout::NDHWC);
        NNOPS_EXPECT_EQ(gs_descs[0].dtype, DataType::f32);

        std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
        TensorView out_cl(
            std::span<const int64_t>(gs_descs[0].dims.data(),
                                     static_cast<size_t>(gs_descs[0].rank)),
            DataType::f32, gs_buf.data(), gs_descs[0].layout);
        const TensorView gs_ins[] = {in_cl, grid};
        grid_sample_run({}, out_cl, gs_ins);

        std::vector<float> res_buf = to_channel_first_data(out_cl);
        const std::vector<int64_t> res_ncdhw_dims = dense_dims_of(out_cl);
        TensorView res_ncdhw(res_ncdhw_dims, DataType::f32, res_buf.data(),
                             TensorLayout::Dense);

        for (size_t i = 0; i < 8; ++i) {
            NNOPS_EXPECT_NEAR(res_ncdhw.ptr<float>()[i], static_cast<float>(i + 1), 1e-4f);
        }
    }
}

NNOPS_TEST(grid_sample_3d_nearest_basic) {
    auto [in_vec, in_ncdhw] = test::make_random_tensor({1, 1, 4, 4, 4});
    const int64_t gshape[] = {1, 3, 3, 3, 3};

    std::vector<float> grid_buf(1 * 3 * 3 * 3 * 3);
    for (size_t i = 0; i < grid_buf.size(); ++i) {
        grid_buf[i] = static_cast<float>(rand()) / static_cast<float>(RAND_MAX) * 2.0f - 1.0f;
    }
    TensorView grid(gshape, DataType::f32, grid_buf.data(), TensorLayout::Dense);

    {
        std::vector<float> cl_buf = to_channel_last_data(in_ncdhw);
        const std::vector<int64_t> in_cl_dims = cl_dims_of(in_ncdhw);
        TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(),
                         TensorLayout::NDHWC);

        GridSampleAttributes attrs;
        attrs.mode = GridSampleMode::Nearest;
        auto d_in = in_cl.desc();
        auto d_grid = grid.desc();
        const TensorDesc gs_in_arr[] = {d_in, d_grid};
        auto gs_descs = grid_sample_desc(attrs, gs_in_arr);
        NNOPS_EXPECT_EQ(gs_descs[0].rank, 5);
        NNOPS_EXPECT_EQ(gs_descs[0].layout, TensorLayout::NDHWC);

        std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
        TensorView out_cl(
            std::span<const int64_t>(gs_descs[0].dims.data(),
                                     static_cast<size_t>(gs_descs[0].rank)),
            DataType::f32, gs_buf.data(), gs_descs[0].layout);
        const TensorView gs_ins[] = {in_cl, grid};
        grid_sample_run(attrs, out_cl, gs_ins);

        std::vector<float> res_buf = to_channel_first_data(out_cl);
        const std::vector<int64_t> res_ncdhw_dims = dense_dims_of(out_cl);
        TensorView res_ncdhw(res_ncdhw_dims, DataType::f32, res_buf.data(),
                             TensorLayout::Dense);

        for (size_t i = 0; i < 27; ++i) {
            NNOPS_EXPECT_TRUE(!std::isnan(res_ncdhw.ptr<float>()[i]));
            NNOPS_EXPECT_TRUE(!std::isinf(res_ncdhw.ptr<float>()[i]));
        }
    }
}

// ============================================================
// Add-to mode
// ============================================================

NNOPS_TEST(grid_sample_add_to) {
    auto [in_vec, in_channel_first] = test::make_random_tensor({1, 1, 4, 4});
    const int64_t gshape[] = {1, 4, 4, 2};

    std::vector<float> grid_buf(1 * 4 * 4 * 2);
    for (int64_t oh = 0; oh < 4; ++oh) {
        for (int64_t ow = 0; ow < 4; ++ow) {
            float gy = (static_cast<float>(oh) + 0.5f) / 2.0f - 1.0f;
            float gx = (static_cast<float>(ow) + 0.5f) / 2.0f - 1.0f;
            grid_buf[(oh * 4 + ow) * 2]     = gy;
            grid_buf[(oh * 4 + ow) * 2 + 1] = gx;
        }
    }
    TensorView grid(gshape, DataType::f32, grid_buf.data(), TensorLayout::Dense);

    {
        std::vector<float> cl_buf = to_channel_last_data(in_channel_first);
        const std::vector<int64_t> in_cl_dims = cl_dims_of(in_channel_first);
        TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(),
                         TensorLayout::NHWC);

        GridSampleAttributes attrs;
        attrs.add_to = true;
        auto d_in = in_cl.desc();
        auto d_grid = grid.desc();
        const TensorDesc gs_in_arr[] = {d_in, d_grid};
        auto gs_descs = grid_sample_desc(attrs, gs_in_arr);
        NNOPS_EXPECT_EQ(gs_descs[0].rank, 4);
        NNOPS_EXPECT_EQ(gs_descs[0].layout, TensorLayout::NHWC);
        NNOPS_EXPECT_EQ(gs_descs[0].dtype, DataType::f32);

        std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
        TensorView out_cl(
            std::span<const int64_t>(gs_descs[0].dims.data(),
                                     static_cast<size_t>(gs_descs[0].rank)),
            DataType::f32, gs_buf.data(), gs_descs[0].layout);

        std::fill(gs_buf.begin(), gs_buf.end(), 0.5f);

        const TensorView gs_ins[] = {in_cl, grid};
        grid_sample_run(attrs, out_cl, gs_ins);

        std::vector<float> res_buf = to_channel_first_data(out_cl);
        const std::vector<int64_t> res_channel_first_dims = dense_dims_of(out_cl);
        TensorView res_channel_first(res_channel_first_dims, DataType::f32, res_buf.data(),
                                     TensorLayout::Dense);

        for (size_t i = 0; i < 16; ++i) {
            NNOPS_EXPECT_TRUE(!std::isnan(res_channel_first.ptr<float>()[i]));
            NNOPS_EXPECT_TRUE(!std::isinf(res_channel_first.ptr<float>()[i]));
        }
    }
}

// ============================================================
// Multi-sample batch test
// ============================================================

NNOPS_TEST(grid_sample_multisample) {
    auto [in_vec, in_channel_first] = test::make_random_tensor({2, 1, 4, 4});
    const int64_t gshape[] = {2, 3, 3, 2};

    std::vector<float> grid_buf(2 * 3 * 3 * 2);
    for (size_t i = 0; i < grid_buf.size(); ++i) {
        grid_buf[i] = static_cast<float>(rand()) / static_cast<float>(RAND_MAX) * 2.0f - 1.0f;
    }
    TensorView grid(gshape, DataType::f32, grid_buf.data(), TensorLayout::Dense);

    {
        std::vector<float> cl_buf = to_channel_last_data(in_channel_first);
        const std::vector<int64_t> in_cl_dims = cl_dims_of(in_channel_first);
        TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(),
                         TensorLayout::NHWC);

        auto d_in = in_cl.desc();
        auto d_grid = grid.desc();
        const TensorDesc gs_in_arr[] = {d_in, d_grid};
        auto gs_descs = grid_sample_desc({}, gs_in_arr);
        NNOPS_EXPECT_EQ(gs_descs[0].rank, 4);
        NNOPS_EXPECT_EQ(gs_descs[0].layout, TensorLayout::NHWC);
        NNOPS_EXPECT_EQ(gs_descs[0].dtype, DataType::f32);
        // [N, OH, OW, C]
        NNOPS_EXPECT_EQ(gs_descs[0].dims[0], 2);
        NNOPS_EXPECT_EQ(gs_descs[0].dims[1], 3);
        NNOPS_EXPECT_EQ(gs_descs[0].dims[2], 3);
        NNOPS_EXPECT_EQ(gs_descs[0].dims[3], 1);

        std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
        TensorView out_cl(
            std::span<const int64_t>(gs_descs[0].dims.data(),
                                     static_cast<size_t>(gs_descs[0].rank)),
            DataType::f32, gs_buf.data(), gs_descs[0].layout);
        const TensorView gs_ins[] = {in_cl, grid};
        grid_sample_run({}, out_cl, gs_ins);

        std::vector<float> res_buf = to_channel_first_data(out_cl);
        const std::vector<int64_t> res_channel_first_dims = dense_dims_of(out_cl);
        TensorView res_channel_first(res_channel_first_dims, DataType::f32, res_buf.data(),
                                     TensorLayout::Dense);

        for (size_t i = 0; i < 18; ++i) {
            NNOPS_EXPECT_TRUE(!std::isnan(res_channel_first.ptr<float>()[i]));
            NNOPS_EXPECT_TRUE(!std::isinf(res_channel_first.ptr<float>()[i]));
        }
    }
}

// ============================================================
// Align corners: 2D edge cases
// ============================================================

NNOPS_TEST(grid_sample_2d_align_corners_corners_exact) {
    const int64_t ishape[] = {1, 1, 3, 3};
    const int64_t gshape[] = {1, 3, 3, 2};

    float in_data[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};

    TensorView in_channel_first(ishape, DataType::f32, in_data, TensorLayout::Dense);

    std::vector<float> grid_buf(1 * 3 * 3 * 2);
    for (int64_t oh = 0; oh < 3; ++oh) {
        for (int64_t ow = 0; ow < 3; ++ow) {
            float gy = static_cast<float>(oh) / 1.0f - 1.0f;
            float gx = static_cast<float>(ow) / 1.0f - 1.0f;
            grid_buf[(oh * 3 + ow) * 2]     = gy;
            grid_buf[(oh * 3 + ow) * 2 + 1] = gx;
        }
    }
    TensorView grid(gshape, DataType::f32, grid_buf.data(), TensorLayout::Dense);

    {
        std::vector<float> cl_buf = to_channel_last_data(in_channel_first);
        const std::vector<int64_t> in_cl_dims = cl_dims_of(in_channel_first);
        TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(),
                         TensorLayout::NHWC);

        GridSampleAttributes attrs;
        attrs.align_corners = true;
        auto d_in = in_cl.desc();
        auto d_grid = grid.desc();
        const TensorDesc gs_in_arr[] = {d_in, d_grid};
        auto gs_descs = grid_sample_desc(attrs, gs_in_arr);
        NNOPS_EXPECT_EQ(gs_descs[0].rank, 4);
        NNOPS_EXPECT_EQ(gs_descs[0].layout, TensorLayout::NHWC);
        NNOPS_EXPECT_EQ(gs_descs[0].dtype, DataType::f32);

        std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
        TensorView out_cl(
            std::span<const int64_t>(gs_descs[0].dims.data(),
                                     static_cast<size_t>(gs_descs[0].rank)),
            DataType::f32, gs_buf.data(), gs_descs[0].layout);
        const TensorView gs_ins[] = {in_cl, grid};
        grid_sample_run(attrs, out_cl, gs_ins);

        std::vector<float> res_buf = to_channel_first_data(out_cl);
        const std::vector<int64_t> res_channel_first_dims = dense_dims_of(out_cl);
        TensorView res_channel_first(res_channel_first_dims, DataType::f32, res_buf.data(),
                                     TensorLayout::Dense);

        for (int i = 0; i < 9; ++i) {
            NNOPS_EXPECT_NEAR(res_channel_first.ptr<float>()[i], in_data[i], 1e-5f);
        }
    }
}

// ============================================================
// Partial C8 tests (zero-padded, all C8 blocks use SIMD)
// ============================================================

NNOPS_TEST(grid_sample_partial_channels) {
    auto [in_vec, in_channel_first] = test::make_random_tensor({1, 3, 4, 4});
    const int64_t gshape[] = {1, 4, 4, 2};

    std::vector<float> grid_buf(1 * 4 * 4 * 2);
    for (int64_t oh = 0; oh < 4; ++oh) {
        for (int64_t ow = 0; ow < 4; ++ow) {
            float gy = (static_cast<float>(oh) + 0.5f) / 2.0f - 1.0f;
            float gx = (static_cast<float>(ow) + 0.5f) / 2.0f - 1.0f;
            grid_buf[(oh * 4 + ow) * 2]     = gy;
            grid_buf[(oh * 4 + ow) * 2 + 1] = gx;
        }
    }
    TensorView grid(gshape, DataType::f32, grid_buf.data(), TensorLayout::Dense);

    {
        std::vector<float> cl_buf = to_channel_last_data(in_channel_first);
        const std::vector<int64_t> in_cl_dims = cl_dims_of(in_channel_first);
        TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(),
                         TensorLayout::NHWC);

        auto d_in = in_cl.desc();
        auto d_grid = grid.desc();
        const TensorDesc gs_in_arr[] = {d_in, d_grid};
        auto gs_descs = grid_sample_desc({}, gs_in_arr);
        NNOPS_EXPECT_EQ(gs_descs[0].rank, 4);
        NNOPS_EXPECT_EQ(gs_descs[0].layout, TensorLayout::NHWC);
        NNOPS_EXPECT_EQ(gs_descs[0].dtype, DataType::f32);

        std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
        TensorView out_cl(
            std::span<const int64_t>(gs_descs[0].dims.data(),
                                     static_cast<size_t>(gs_descs[0].rank)),
            DataType::f32, gs_buf.data(), gs_descs[0].layout);
        const TensorView gs_ins[] = {in_cl, grid};
        grid_sample_run({}, out_cl, gs_ins);

        std::vector<float> res_buf = to_channel_first_data(out_cl);
        const std::vector<int64_t> res_channel_first_dims = dense_dims_of(out_cl);
        TensorView res_channel_first(res_channel_first_dims, DataType::f32, res_buf.data(),
                                     TensorLayout::Dense);

        for (size_t i = 0; i < 48; ++i) {
            NNOPS_EXPECT_TRUE(!std::isnan(res_channel_first.ptr<float>()[i]));
            NNOPS_EXPECT_TRUE(!std::isinf(res_channel_first.ptr<float>()[i]));
        }
    }
}

// ============================================================
// 2D Bicubic tests
// ============================================================

namespace {

void bicubic_ref_coeffs(float x, float c[4])
{
    constexpr float A = -0.75f;
    x = std::fabs(x);
    c[0] = ((A * (x + 1.0f) - 5.0f * A) * (x + 1.0f) + 8.0f * A) * (x + 1.0f) - 4.0f * A;
    c[1] = ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
    c[2] = ((A + 2.0f) * (1.0f - x) - (A + 3.0f)) * (1.0f - x) * (1.0f - x) + 1.0f;
    c[3] = ((A * (2.0f - x) - 5.0f * A) * (2.0f - x) + 8.0f * A) * (2.0f - x) - 4.0f * A;
}

float bicubic_ref_reflect(float x, float lo, float hi)
{
    const float range = hi - lo;
    if (!(range > 0.0f)) { return lo; }
    if (x < lo) {
        const float d = lo - x;
        const int64_t n = static_cast<int64_t>(d / range);
        const float r = d - static_cast<float>(n) * range;
        return (n % 2 == 0) ? (lo + r) : (hi - r);
    }
    if (x > hi) {
        const float d = x - hi;
        const int64_t n = static_cast<int64_t>(d / range);
        const float r = d - static_cast<float>(n) * range;
        return (n % 2 == 0) ? (hi - r) : (lo + r);
    }
    return x;
}

int64_t bicubic_ref_tap(int64_t i, int64_t size, bool align, GridSamplePaddingMode pad)
{
    switch (pad) {
    case GridSamplePaddingMode::Border:
        return std::max<int64_t>(0, std::min(i, size - 1));
    case GridSamplePaddingMode::Reflection: {
        const float lo = align ? 0.0f : -0.5f;
        const float hi = align ? static_cast<float>(size - 1) : static_cast<float>(size) - 0.5f;
        const float r = bicubic_ref_reflect(static_cast<float>(i), lo, hi);
        return std::max<int64_t>(0, std::min(static_cast<int64_t>(r), size - 1));
    }
    case GridSamplePaddingMode::Zeros:
    default:
        return (i >= 0 && i < size) ? i : -1;
    }
}

/// Scalar reference for 2D bicubic over NHWC data, with the same coordinate
/// order as the kernels (grid[0] -> height, grid[1] -> width).
std::vector<float> bicubic_reference(const std::vector<float>& cl, int64_t N, int64_t IH,
                                     int64_t IW, int64_t C, const std::vector<float>& grid,
                                     int64_t OH, int64_t OW, bool align,
                                     GridSamplePaddingMode pad)
{
    auto pix = [&](float c, int64_t size) {
        return align ? (c + 1.0f) * static_cast<float>(size - 1) * 0.5f
                     : ((c + 1.0f) * static_cast<float>(size) - 1.0f) * 0.5f;
    };
    std::vector<float> out(static_cast<size_t>(N * OH * OW * C), 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t oh = 0; oh < OH; ++oh) {
            for (int64_t ow = 0; ow < OW; ++ow) {
                const float* gp = &grid[static_cast<size_t>(((n * OH + oh) * OW + ow) * 2)];
                const float py = pix(gp[0], IH);
                const float pz = pix(gp[1], IW);
                const float fy = std::floor(py);
                const float fx = std::floor(pz);
                const int64_t yb = static_cast<int64_t>(fy);
                const int64_t xb = static_cast<int64_t>(fx);
                float wy[4], wx[4];
                bicubic_ref_coeffs(py - fy, wy);
                bicubic_ref_coeffs(pz - fx, wx);
                for (int64_t c = 0; c < C; ++c) {
                    float acc = 0.0f;
                    for (int iy = 0; iy < 4; ++iy) {
                        const int64_t yy = bicubic_ref_tap(yb - 1 + iy, IH, align, pad);
                        if (yy < 0) { continue; }
                        for (int ix = 0; ix < 4; ++ix) {
                            const int64_t xx = bicubic_ref_tap(xb - 1 + ix, IW, align, pad);
                            if (xx < 0) { continue; }
                            const float v = cl[static_cast<size_t>(
                                ((n * IH + yy) * IW + xx) * C + c)];
                            acc += wy[iy] * wx[ix] * v;
                        }
                    }
                    out[static_cast<size_t>(((n * OH + oh) * OW + ow) * C + c)] = acc;
                }
            }
        }
    }
    return out;
}

}  // namespace

NNOPS_TEST(grid_sample_cubic_identity_pixel_centers) {
    // Sampling exactly at pixel centers (fractional part 0) selects the center
    // tap alone: cubic weights are [0, 1, 0, 0]. C = 9 exercises the 8-lane body
    // and the scalar tail.
    auto [in_vec, in_cf] = test::make_random_tensor({1, 9, 4, 5});
    std::vector<float> cl_buf = to_channel_last_data(in_cf);
    const std::vector<int64_t> in_cl_dims = cl_dims_of(in_cf);

    for (const bool align : {false, true}) {
        std::vector<float> grid_buf(1 * 4 * 5 * 2);
        for (int64_t oh = 0; oh < 4; ++oh) {
            for (int64_t ow = 0; ow < 5; ++ow) {
                float gy, gx;
                if (align) {
                    gy = 2.0f * static_cast<float>(oh) / 3.0f - 1.0f;
                    gx = 2.0f * static_cast<float>(ow) / 4.0f - 1.0f;
                } else {
                    gy = (2.0f * (static_cast<float>(oh) + 0.5f)) / 4.0f - 1.0f;
                    gx = (2.0f * (static_cast<float>(ow) + 0.5f)) / 5.0f - 1.0f;
                }
                const size_t idx = static_cast<size_t>((oh * 5 + ow) * 2);
                grid_buf[idx] = gy;
                grid_buf[idx + 1] = gx;
            }
        }
        const int64_t gshape[] = {1, 4, 5, 2};
        TensorView grid(gshape, DataType::f32, grid_buf.data(), TensorLayout::Dense);
        TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(), TensorLayout::NHWC);

        GridSampleAttributes attrs;
        attrs.mode = GridSampleMode::Cubic;
        attrs.align_corners = align;
        const TensorDesc gs_in_arr[] = {in_cl.desc(), grid.desc()};
        auto gs_descs = grid_sample_desc(attrs, gs_in_arr);
        NNOPS_EXPECT_EQ(gs_descs[0].rank, 4);
        NNOPS_EXPECT_EQ(gs_descs[0].layout, TensorLayout::NHWC);
        NNOPS_EXPECT_EQ(gs_descs[0].dims[1], 4);
        NNOPS_EXPECT_EQ(gs_descs[0].dims[2], 5);
        NNOPS_EXPECT_EQ(gs_descs[0].dims[3], 9);

        std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
        TensorView out_cl(
            std::span<const int64_t>(gs_descs[0].dims.data(),
                                     static_cast<size_t>(gs_descs[0].rank)),
            DataType::f32, gs_buf.data(), gs_descs[0].layout);
        const TensorView gs_ins[] = {in_cl, grid};
        NNOPS_EXPECT_TRUE(is_ok(grid_sample_run(attrs, out_cl, gs_ins)));

        NNOPS_EXPECT_EQ(gs_buf.size(), cl_buf.size());
        for (size_t i = 0; i < cl_buf.size(); ++i) {
            NNOPS_EXPECT_NEAR(gs_buf[i], cl_buf[i], 1e-5f);
        }
    }
}

NNOPS_TEST(grid_sample_cubic_padding_constants) {
    // Constant ones, align_corners=true, sampling at (row 1.5, col 0.5).
    // Height taps 0..3 are all in bounds (sum 1). Width taps 1..4 with tap 4
    // out of bounds: the weights at frac 0.5 are [-0.09375, 0.59375, 0.59375,
    // -0.09375], so zeros drops -0.09375 (result 1.09375), border clamps tap 4
    // to 3 (sum stays 1), reflection maps it in bounds (sum stays 1).
    const int64_t ishape[] = {1, 1, 4, 4};
    float in_data[16];
    for (float& v : in_data) { v = 1.0f; }
    TensorView in_cf(ishape, DataType::f32, in_data);
    std::vector<float> cl_buf = to_channel_last_data(in_cf);
    const std::vector<int64_t> in_cl_dims = cl_dims_of(in_cf);
    TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(), TensorLayout::NHWC);

    // pixel 1.5 -> norm 0; pixel 0.5 -> norm 2*0.5/3 - 1 = -2/3.
    const int64_t gshape[] = {1, 1, 1, 2};
    float grid_data[2] = {0.0f, -2.0f / 3.0f};
    TensorView grid(gshape, DataType::f32, grid_data, TensorLayout::Dense);

    const struct { GridSamplePaddingMode pad; float expected; } cases[] = {
        {GridSamplePaddingMode::Zeros, 1.09375f},
        {GridSamplePaddingMode::Border, 1.0f},
        {GridSamplePaddingMode::Reflection, 1.0f},
    };
    for (const auto& tc : cases) {
        GridSampleAttributes attrs;
        attrs.mode = GridSampleMode::Cubic;
        attrs.align_corners = true;
        attrs.padding_mode = tc.pad;
        const TensorDesc gs_in_arr[] = {in_cl.desc(), grid.desc()};
        auto gs_descs = grid_sample_desc(attrs, gs_in_arr);
        NNOPS_EXPECT_EQ(gs_descs[0].rank, 4);
        std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
        TensorView out_cl(
            std::span<const int64_t>(gs_descs[0].dims.data(),
                                     static_cast<size_t>(gs_descs[0].rank)),
            DataType::f32, gs_buf.data(), gs_descs[0].layout);
        const TensorView gs_ins[] = {in_cl, grid};
        NNOPS_EXPECT_TRUE(is_ok(grid_sample_run(attrs, out_cl, gs_ins)));
        NNOPS_EXPECT_NEAR(gs_buf[0], tc.expected, 1e-5f);
    }
}

NNOPS_TEST(grid_sample_cubic_matches_reference) {
    auto [in_vec, in_cf] = test::make_random_tensor({1, 3, 5, 6});
    std::vector<float> cl_buf = to_channel_last_data(in_cf);
    const std::vector<int64_t> in_cl_dims = cl_dims_of(in_cf);

    const int64_t OH = 4, OW = 4;
    std::vector<float> grid_buf(static_cast<size_t>(OH * OW * 2));
    for (int64_t oh = 0; oh < OH; ++oh) {
        for (int64_t ow = 0; ow < OW; ++ow) {
            // Range about [-1.4, 1.4] to hit in-bounds, boundary and padding
            // regions, with distinct row/column patterns on a non-square plane.
            const size_t idx = static_cast<size_t>((oh * OW + ow) * 2);
            grid_buf[idx] = -1.4f + 2.8f * static_cast<float>((oh * 7 + ow * 3) % 17) / 16.0f;
            grid_buf[idx + 1] = -1.4f + 2.8f * static_cast<float>((oh * 5 + ow * 11) % 17) / 16.0f;
        }
    }
    const int64_t gshape[] = {1, OH, OW, 2};
    TensorView grid(gshape, DataType::f32, grid_buf.data(), TensorLayout::Dense);
    TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(), TensorLayout::NHWC);

    const GridSamplePaddingMode pads[] = {
        GridSamplePaddingMode::Zeros, GridSamplePaddingMode::Border,
        GridSamplePaddingMode::Reflection,
    };
    for (const bool align : {false, true}) {
        for (const GridSamplePaddingMode pad : pads) {
            GridSampleAttributes attrs;
            attrs.mode = GridSampleMode::Cubic;
            attrs.align_corners = align;
            attrs.padding_mode = pad;
            const TensorDesc gs_in_arr[] = {in_cl.desc(), grid.desc()};
            auto gs_descs = grid_sample_desc(attrs, gs_in_arr);
            std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
            TensorView out_cl(
                std::span<const int64_t>(gs_descs[0].dims.data(),
                                         static_cast<size_t>(gs_descs[0].rank)),
                DataType::f32, gs_buf.data(), gs_descs[0].layout);
            const TensorView gs_ins[] = {in_cl, grid};
            NNOPS_EXPECT_TRUE(is_ok(grid_sample_run(attrs, out_cl, gs_ins)));

            const auto ref = bicubic_reference(cl_buf, 1, 5, 6, 3, grid_buf, OH, OW, align, pad);
            NNOPS_EXPECT_EQ(ref.size(), gs_buf.size());
            for (size_t i = 0; i < ref.size(); ++i) {
                NNOPS_EXPECT_NEAR(gs_buf[i], ref[i], 1e-4f);
            }
        }
    }
}

NNOPS_TEST(grid_sample_cubic_f16_identity) {
    auto [in_vec, in_cf] = test::make_random_tensor({1, 3, 4, 4});
    std::vector<float> cl_f32 = to_channel_last_data(in_cf);
    auto cl_f16 = test::f32_to_f16(cl_f32);
    const std::vector<int64_t> in_cl_dims = cl_dims_of(in_cf);

    std::vector<float> grid_buf(1 * 4 * 4 * 2);
    for (int64_t oh = 0; oh < 4; ++oh) {
        for (int64_t ow = 0; ow < 4; ++ow) {
            const size_t idx = static_cast<size_t>((oh * 4 + ow) * 2);
            grid_buf[idx] = (2.0f * (static_cast<float>(oh) + 0.5f)) / 4.0f - 1.0f;
            grid_buf[idx + 1] = (2.0f * (static_cast<float>(ow) + 0.5f)) / 4.0f - 1.0f;
        }
    }
    const int64_t gshape[] = {1, 4, 4, 2};
    TensorView grid(gshape, DataType::f32, grid_buf.data(), TensorLayout::Dense);
    TensorView in_cl(in_cl_dims, DataType::f16, cl_f16.data(), TensorLayout::NHWC);

    GridSampleAttributes attrs;
    attrs.mode = GridSampleMode::Cubic;
    const TensorDesc gs_in_arr[] = {in_cl.desc(), grid.desc()};
    auto gs_descs = grid_sample_desc(attrs, gs_in_arr);
    NNOPS_EXPECT_EQ(gs_descs[0].dtype, DataType::f16);
    std::vector<nnops::backend::cpu::half> out_buf(
        static_cast<size_t>(gs_descs[0].numel()));
    TensorView out_cl(
        std::span<const int64_t>(gs_descs[0].dims.data(),
                                 static_cast<size_t>(gs_descs[0].rank)),
        DataType::f16, out_buf.data(), gs_descs[0].layout);
    const TensorView gs_ins[] = {in_cl, grid};
    NNOPS_EXPECT_TRUE(is_ok(grid_sample_run(attrs, out_cl, gs_ins)));

    for (size_t i = 0; i < cl_f16.size(); ++i) {
        NNOPS_EXPECT_NEAR(simd::s_load(&out_buf[i]), cl_f32[i], 2e-2f);
    }
}

NNOPS_TEST(grid_sample_cubic_rejects_3d) {
    const int64_t ishape[] = {1, 2, 2, 2, 2};  // dense NCDHW -> NDHWC
    std::vector<float> in_buf(16, 1.0f);
    TensorView in_cf(ishape, DataType::f32, in_buf.data());
    std::vector<float> cl_buf = to_channel_last_data(in_cf);
    const std::vector<int64_t> in_cl_dims = cl_dims_of(in_cf);
    TensorView in_cl(in_cl_dims, DataType::f32, cl_buf.data(), TensorLayout::NDHWC);

    const int64_t gshape[] = {1, 2, 2, 2, 3};
    std::vector<float> grid_buf(1 * 2 * 2 * 2 * 3, 0.0f);
    TensorView grid(gshape, DataType::f32, grid_buf.data(), TensorLayout::Dense);

    GridSampleAttributes attrs;
    attrs.mode = GridSampleMode::Cubic;
    const TensorDesc gs_in_arr[] = {in_cl.desc(), grid.desc()};
    auto gs_descs = grid_sample_desc(attrs, gs_in_arr);
    NNOPS_EXPECT_EQ(gs_descs[0].rank, 5);
    std::vector<float> gs_buf(static_cast<size_t>(gs_descs[0].numel()));
    TensorView out_cl(
        std::span<const int64_t>(gs_descs[0].dims.data(),
                                 static_cast<size_t>(gs_descs[0].rank)),
        DataType::f32, gs_buf.data(), gs_descs[0].layout);
    const TensorView gs_ins[] = {in_cl, grid};
    NNOPS_EXPECT_EQ(grid_sample_run(attrs, out_cl, gs_ins), Status::unsupported);
}
#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_general_test_grid_sample_cpp {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::cg;



// =========================================================================
//  GridSample
// =========================================================================

NNOPS_TEST(cuda_grid_sample_2d) {
    const std::vector<int64_t> gshape = {1, 3, 4, 2};
    HostTensor x = cg_as_nhwc(cg_rand_t({1, 4, 5, 3}, DataType::f32, false, 301, -1.0f, 1.0f));
    HostTensor grid = cg_rand_t({1, 3, 4, 2}, DataType::f32, false, 307, -1.25f, 1.25f);
    for (GridSampleMode mode : {GridSampleMode::Bilinear, GridSampleMode::Nearest}) {
        for (GridSamplePaddingMode pad :
             {GridSamplePaddingMode::Zeros, GridSamplePaddingMode::Border,
              GridSamplePaddingMode::Reflection}) {
            for (bool align : {false, true}) {
                GridSampleAttributes a;
                a.mode = mode;
                a.padding_mode = pad;
                a.align_corners = align;
                cg_check(free_op(a, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return grid_sample_output_desc(at, d, o); },
                                  [](auto& a, auto o, auto i, auto& c) {
                                      return grid_sample(a, o[0], i[0], i[1], c);
                                  }), {&x, &grid}, 1e-6,
                      "grid_sample 2d f32");
            }
        }
    }
    // f16 image and a residual add.
    HostTensor hx = cg_as_nhwc(cg_rand_t({1, 4, 5, 3}, DataType::f16, false, 311, -1.0f, 1.0f));
    GridSampleAttributes a;
    a.add_to = true;
    cg_check(free_op(a, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return grid_sample_output_desc(at, d, o); },
                      [](auto& a, auto o, auto i, auto& c) {
                          return grid_sample(a, o[0], i[0], i[1], c);
                      }), {&hx, &grid}, 2e-3,
          "grid_sample 2d f16 add_to");
}


NNOPS_TEST(cuda_grid_sample_3d) {
    HostTensor x = cg_as_ndhwc(cg_rand_t({1, 3, 4, 5, 2}, DataType::f32, false, 313, -1.0f, 1.0f));
    HostTensor grid = cg_rand_t({1, 2, 3, 2, 3}, DataType::f32, false, 317, -1.25f, 1.25f);
    for (GridSampleMode mode : {GridSampleMode::Bilinear, GridSampleMode::Nearest}) {
        GridSampleAttributes a;
        a.mode = mode;
        cg_check(free_op(a, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return grid_sample_output_desc(at, d, o); },
                          [](auto& a, auto o, auto i, auto& c) {
                              return grid_sample(a, o[0], i[0], i[1], c);
                          }), {&x, &grid}, 1e-6,
              "grid_sample 3d f32");
    }
    GridSampleAttributes a;
    a.padding_mode = GridSamplePaddingMode::Reflection;
    a.align_corners = true;
    cg_check(free_op(a, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return grid_sample_output_desc(at, d, o); },
                      [](auto& a, auto o, auto i, auto& c) {
                          return grid_sample(a, o[0], i[0], i[1], c);
                      }), {&x, &grid}, 1e-6,
          "grid_sample 3d reflection");
}

}  // namespace cuda_merged_general_test_grid_sample_cpp
#endif  // NNOPS_HAS_CUDA
