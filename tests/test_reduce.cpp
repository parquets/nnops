/// @file test_reduce.cpp
/// @brief Tests for the Reduce operator (Sum, Min, Max, Mean).
///
/// Dense 1D/2D/3D, keepdims, negative axes, NHWC and f16. The 1D/2D
/// expected values are hand-computed next to the asserts; the random-data
/// tests build a scalar reference over the same buffer. A negative axis wraps
/// from the end, so the negative-axis test runs axis=2 and axis=-1 on one
/// input and compares the two outputs.
///
/// The layout section converts a dense input to the channel-last view, reduces,
/// and compares the result against the dense reduce in logical order. The axis
/// numbering follows the channel-last dims, so the helper translates the dense
/// axis it was given. A rank-dropping reduce on an NHWC input produces a Dense
/// output -- dropping an axis shifts whichever axis C sat on, so the tag cannot
/// describe the shorter
/// rank any more -- while keepdims keeps the rank and the NHWC tag.
///
/// f16 goes through the SIMD f16 path and is compared against the f32
/// reference at 5e-2 rather than round-tripped.

#include "nnops/ops/reduce.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "common/random_tensor.hpp"
#include "common/channel_last.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <span>
#include "nnops/nnops.hpp"
#include "nnops/ops/cast.hpp"   // not in the umbrella header
#include "nnops/ops/cumsum.hpp" // ditto
#include "nnops/ops/softmax.hpp"
#include "nnops/ops/topk.hpp"
#include "nnops/ops/pool1d.hpp" // not in the umbrella header
#include "common/cuda_test_helper.hpp"
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_general_helpers.hpp"

using namespace nnops;

namespace {

/// The two calls every case makes: the descriptor query, then the run
/// keeps the one-element list the test bodies index.
std::vector<TensorDesc> reduce_desc(const ReduceAttributes& attrs,
                                    std::span<const TensorDesc> inputs)
{
    TensorDesc out;
    if (!is_ok(reduce_output_desc(attrs, inputs, out))) {
        return {};
    }
    return {out};
}

Status reduce_run(const ReduceAttributes& attrs, TensorView& out,
                  std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return reduce(attrs, out, inputs[0], ctx);
}

Status reduce_run(const ReduceAttributes& attrs, std::span<TensorView> outs,
                  std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return reduce(attrs, outs[0], inputs[0], ctx);
}

}  // namespace

// ============================================================
// 1D tests
// ============================================================

NNOPS_TEST(reduce_1d_sum) {
    const int64_t shape[] = {5};
    float in_data[]  = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    float out_data[1] = {0};

    TensorView input(shape, DataType::f32, in_data);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Sum;
    attrs.axes = {0};

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    auto descs = reduce_desc(attrs, arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 0);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    auto output = nnops::test::make_channel_first(descs[0], out_data);
    const TensorView ins[] = {input};
    reduce_run(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_data[0], 15.0f, 1e-6f);
}

NNOPS_TEST(reduce_1d_max) {
    const int64_t shape[] = {5};
    float in_data[]  = {1.0f, 5.0f, 3.0f, 2.0f, 4.0f};
    float out_data[1] = {0};

    TensorView input(shape, DataType::f32, in_data);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Max;
    attrs.axes = {0};

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    auto descs = reduce_desc(attrs, arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 0);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    auto output = nnops::test::make_channel_first(descs[0], out_data);
    const TensorView ins[] = {input};
    reduce_run(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_data[0], 5.0f, 1e-6f);
}

NNOPS_TEST(reduce_1d_min) {
    const int64_t shape[] = {5};
    float in_data[]  = {3.0f, 1.0f, 5.0f, 2.0f, 4.0f};
    float out_data[1] = {0};

    TensorView input(shape, DataType::f32, in_data);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Min;
    attrs.axes = {0};

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    auto descs = reduce_desc(attrs, arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 0);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    auto output = nnops::test::make_channel_first(descs[0], out_data);
    const TensorView ins[] = {input};
    reduce_run(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_data[0], 1.0f, 1e-6f);
}

NNOPS_TEST(reduce_1d_mean) {
    const int64_t shape[] = {5};
    float in_data[]  = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    float out_data[1] = {0};

    TensorView input(shape, DataType::f32, in_data);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Mean;
    attrs.axes = {0};

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    auto descs = reduce_desc(attrs, arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 0);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    auto output = nnops::test::make_channel_first(descs[0], out_data);
    const TensorView ins[] = {input};
    reduce_run(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_data[0], 3.0f, 1e-6f);
}

NNOPS_TEST(reduce_1d_keepdims) {
    const int64_t shape[] = {5};
    float in_data[]  = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    float out_data[1] = {0};

    TensorView input(shape, DataType::f32, in_data);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Sum;
    attrs.axes = {0};
    attrs.keepdims = true;

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    auto descs = reduce_desc(attrs, arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 1);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 1);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    auto output = nnops::test::make_channel_first(descs[0], out_data);
    const TensorView ins[] = {input};
    reduce_run(attrs, output, ins);

    NNOPS_EXPECT_EQ(output.rank(), 1);
    NNOPS_EXPECT_EQ(output.shape(0), 1);
    NNOPS_EXPECT_NEAR(out_data[0], 15.0f, 1e-6f);
}

// ============================================================
// 2D tests
// ============================================================

NNOPS_TEST(reduce_2d_axis0_sum) {
    const int64_t shape[] = {3, 4};
    // [[1,2,3,4], [5,6,7,8], [9,10,11,12]]
    float in_data[] = {1,2,3,4, 5,6,7,8, 9,10,11,12};
    float out_data[4] = {0};

    TensorView input(shape, DataType::f32, in_data);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Sum;
    attrs.axes = {0};

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    auto descs = reduce_desc(attrs, arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 1);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 4);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    auto output = nnops::test::make_channel_first(descs[0], out_data);
    const TensorView ins[] = {input};
    reduce_run(attrs, output, ins);

    // Column sums: 1+5+9=15, 2+6+10=18, 3+7+11=21, 4+8+12=24
    NNOPS_EXPECT_NEAR(out_data[0], 15.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[1], 18.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[2], 21.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[3], 24.0f, 1e-6f);
}

NNOPS_TEST(reduce_2d_axis1_max) {
    const int64_t shape[] = {2, 3};
    // [[1, 5, 3], [4, 2, 6]]
    float in_data[] = {1, 5, 3, 4, 2, 6};
    float out_data[2] = {0};

    TensorView input(shape, DataType::f32, in_data);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Max;
    attrs.axes = {1};

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    auto descs = reduce_desc(attrs, arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 1);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 2);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    auto output = nnops::test::make_channel_first(descs[0], out_data);
    const TensorView ins[] = {input};
    reduce_run(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_data[0], 5.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[1], 6.0f, 1e-6f);
}

NNOPS_TEST(reduce_2d_axis1_min) {
    const int64_t shape[] = {2, 3};
    // [[3, 1, 5], [4, 2, 6]]
    float in_data[] = {3, 1, 5, 4, 2, 6};
    float out_data[2] = {0};

    TensorView input(shape, DataType::f32, in_data);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Min;
    attrs.axes = {1};

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    auto descs = reduce_desc(attrs, arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 1);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 2);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    auto output = nnops::test::make_channel_first(descs[0], out_data);
    const TensorView ins[] = {input};
    reduce_run(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_data[0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[1], 2.0f, 1e-6f);
}

NNOPS_TEST(reduce_2d_axis0_mean) {
    const int64_t shape[] = {2, 3};
    // [[1, 2, 3], [4, 5, 6]]
    float in_data[] = {1, 2, 3, 4, 5, 6};
    float out_data[3] = {0};

    TensorView input(shape, DataType::f32, in_data);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Mean;
    attrs.axes = {0};

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    auto descs = reduce_desc(attrs, arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 1);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 3);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    auto output = nnops::test::make_channel_first(descs[0], out_data);
    const TensorView ins[] = {input};
    reduce_run(attrs, output, ins);

    // (1+4)/2=2.5, (2+5)/2=3.5, (3+6)/2=4.5
    NNOPS_EXPECT_NEAR(out_data[0], 2.5f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[1], 3.5f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[2], 4.5f, 1e-6f);
}

NNOPS_TEST(reduce_2d_keepdims) {
    const int64_t shape[] = {3, 4};
    float in_data[12] = {};
    for (int i = 0; i < 12; ++i) { in_data[i] = static_cast<float>(i + 1); }
    float out_data[3] = {0};

    TensorView input(shape, DataType::f32, in_data);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Sum;
    attrs.axes = {1};
    attrs.keepdims = true;

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    auto descs = reduce_desc(attrs, arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 2);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 3);
    NNOPS_EXPECT_EQ(descs[0].dims[1], 1);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    auto output = nnops::test::make_channel_first(descs[0], out_data);
    const TensorView ins[] = {input};
    reduce_run(attrs, output, ins);

    NNOPS_EXPECT_EQ(output.rank(), 2);
    NNOPS_EXPECT_EQ(output.shape(0), 3);
    NNOPS_EXPECT_EQ(output.shape(1), 1);
    // Row 0: 1+2+3+4=10, Row 1: 5+6+7+8=26, Row 2: 9+10+11+12=42
    NNOPS_EXPECT_NEAR(out_data[0], 10.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[1], 26.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[2], 42.0f, 1e-6f);
}

// ============================================================
// Negative axis
// ============================================================

NNOPS_TEST(reduce_negative_axis) {
    const int64_t shape[] = {3, 4, 5};
    auto [in_vec, input] = test::make_random_tensor(shape, 0.0f, 1.0f, 99);

    ReduceAttributes attrs1;
    attrs1.type = ReduceType::Sum;
    attrs1.axes = {2};  // last axis (positive)

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    auto descs1 = reduce_desc(attrs1, arr);

    NNOPS_EXPECT_EQ(descs1[0].rank, 2);
    NNOPS_EXPECT_EQ(descs1[0].dims[0], 3);
    NNOPS_EXPECT_EQ(descs1[0].dims[1], 4);

    std::vector<float> out1(static_cast<size_t>(descs1[0].numel()));
    auto output1 = nnops::test::make_channel_first(descs1[0], out1.data());
    const TensorView ins1[] = {input};
    reduce_run(attrs1, output1, ins1);

    ReduceAttributes attrs2;
    attrs2.type = ReduceType::Sum;
    attrs2.axes = {-1};  // last axis (negative)

    auto descs2 = reduce_desc(attrs2, arr);

    NNOPS_EXPECT_EQ(descs2[0].rank, 2);
    NNOPS_EXPECT_EQ(descs2[0].dims[0], 3);
    NNOPS_EXPECT_EQ(descs2[0].dims[1], 4);

    std::vector<float> out2(static_cast<size_t>(descs2[0].numel()));
    auto output2 = nnops::test::make_channel_first(descs2[0], out2.data());
    const TensorView ins2[] = {input};
    reduce_run(attrs2, output2, ins2);

    for (size_t i = 0; i < out1.size(); ++i) {
        NNOPS_EXPECT_NEAR(out1[i], out2[i], 1e-6f);
    }
}

// ============================================================
// Random data — all four types
// ============================================================

NNOPS_TEST(reduce_random_sum) {
    auto [in_vec, input] = test::make_random_tensor({5, 8}, -10.0f, 10.0f, 200);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Sum;
    attrs.axes = {1};

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    auto descs = reduce_desc(attrs, arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 1);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 5);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {input};
    reduce_run(attrs, output, ins);

    for (int r = 0; r < 5; ++r) {
        float expected = 0.0f;
        for (int c = 0; c < 8; ++c) { expected += in_vec[r * 8 + c]; }
        NNOPS_EXPECT_NEAR(out_buf[r], expected, 1e-4f);
    }
}

NNOPS_TEST(reduce_random_max) {
    auto [in_vec, input] = test::make_random_tensor({3, 10}, -100.0f, 100.0f, 300);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Max;
    attrs.axes = {0};

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    auto descs = reduce_desc(attrs, arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 1);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 10);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {input};
    reduce_run(attrs, output, ins);

    for (int c = 0; c < 10; ++c) {
        float expected = -std::numeric_limits<float>::infinity();
        for (int r = 0; r < 3; ++r) {
            if (in_vec[r * 10 + c] > expected) { expected = in_vec[r * 10 + c]; }
        }
        NNOPS_EXPECT_NEAR(out_buf[c], expected, 1e-6f);
    }
}

NNOPS_TEST(reduce_random_min) {
    auto [in_vec, input] = test::make_random_tensor({4, 7}, -50.0f, 50.0f, 400);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Min;
    attrs.axes = {0};

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    auto descs = reduce_desc(attrs, arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 1);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 7);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {input};
    reduce_run(attrs, output, ins);

    for (int c = 0; c < 7; ++c) {
        float expected = std::numeric_limits<float>::infinity();
        for (int r = 0; r < 4; ++r) {
            if (in_vec[r * 7 + c] < expected) { expected = in_vec[r * 7 + c]; }
        }
        NNOPS_EXPECT_NEAR(out_buf[c], expected, 1e-6f);
    }
}

NNOPS_TEST(reduce_random_mean) {
    auto [in_vec, input] = test::make_random_tensor({6, 5}, -20.0f, 20.0f, 500);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Mean;
    attrs.axes = {1};

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    auto descs = reduce_desc(attrs, arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 1);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 6);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {input};
    reduce_run(attrs, output, ins);

    for (int r = 0; r < 6; ++r) {
        float sum = 0.0f;
        for (int c = 0; c < 5; ++c) { sum += in_vec[r * 5 + c]; }
        NNOPS_EXPECT_NEAR(out_buf[r], sum / 5.0f, 1e-4f);
    }
}

// ============================================================
// 3D tests
// ============================================================

NNOPS_TEST(reduce_3d_middle_axis) {
    const int64_t shape[] = {2, 3, 4};
    auto [in_vec, input] = test::make_random_tensor(shape, -1.0f, 1.0f, 600);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Sum;
    attrs.axes = {1};

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    auto descs = reduce_desc(attrs, arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 2);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 2);
    NNOPS_EXPECT_EQ(descs[0].dims[1], 4);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {input};
    reduce_run(attrs, output, ins);

    for (int i = 0; i < 2; ++i) {
        for (int k = 0; k < 4; ++k) {
            float expected = 0.0f;
            for (int j = 0; j < 3; ++j) {
                expected += in_vec[i * 12 + j * 4 + k];
            }
            NNOPS_EXPECT_NEAR(out_buf[i * 4 + k], expected, 1e-4f);
        }
    }
}

NNOPS_TEST(reduce_3d_first_axis) {
    const int64_t shape[] = {3, 2, 5};
    auto [in_vec, input] = test::make_random_tensor(shape, -5.0f, 5.0f, 700);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Mean;
    attrs.axes = {0};

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    auto descs = reduce_desc(attrs, arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 2);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 2);
    NNOPS_EXPECT_EQ(descs[0].dims[1], 5);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = nnops::test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {input};
    reduce_run(attrs, output, ins);

    for (int j = 0; j < 2; ++j) {
        for (int k = 0; k < 5; ++k) {
            float sum = 0.0f;
            for (int i = 0; i < 3; ++i) {
                sum += in_vec[i * 10 + j * 5 + k];
            }
            NNOPS_EXPECT_NEAR(out_buf[j * 5 + k], sum / 3.0f, 1e-4f);
        }
    }
}

// ============================================================
// Layout tests
// ============================================================

namespace {

/// Convert a dense [N, C, spatial...] view into `target` and return the view;
/// `buf` outlives it. The returned dims are channel-last — [N, spatial..., C] —
/// so the logical order matches the storage.
TensorView to_layout(const TensorView& channel_first, TensorLayout target,
                     std::vector<float>& buf)
{
    const int64_t rank = channel_first.rank();
    const int64_t N = channel_first.shape(0);
    const int64_t C = channel_first.shape(1);
    const int64_t S = channel_first.numel() / (N * C);
    buf = test::to_channel_last(
        std::span<const float>(channel_first.ptr<float>(),
                               static_cast<size_t>(channel_first.numel())), N, C, S);
    int64_t cl_shape[8] = {};
    cl_shape[0] = N;
    for (int64_t d = 2; d < rank; ++d) { cl_shape[d - 1] = channel_first.shape(d); }
    cl_shape[rank - 1] = C;
    return TensorView(std::span<const int64_t>(cl_shape, static_cast<size_t>(rank)),
                      channel_first.data_type(), buf.data(), target);
}

/// Compare two same-dimension views in logical order (any layout).
bool same_logical_f32(const TensorView& a, const TensorView& b)
{
    if (a.rank() != b.rank()) {
        return false;
    }
    for (int64_t d = 0; d < a.rank(); ++d) {
        if (a.shape(d) != b.shape(d)) {
            return false;
        }
    }
    int64_t idx[8] = {};
    const int64_t rank = a.rank();
    const int64_t total = a.numel();
    for (int64_t flat = 0; flat < total; ++flat) {
        int64_t off_a = 0;
        int64_t off_b = 0;
        for (int64_t d = 0; d < rank; ++d) {
            off_a += idx[d] * a.stride_elems(d);
            off_b += idx[d] * b.stride_elems(d);
        }
        const float x = a.ptr<float>()[off_a];
        const float y = b.ptr<float>()[off_b];
        // Mean's reciprocal multiply can differ by an ulp from a divide.
        if (std::fabs(x - y) > 1e-5f + 1e-5f * std::fabs(y)) {
            return false;
        }
        for (int64_t d = rank - 1; d >= 0; --d) {
            if (++idx[d] < a.shape(d)) {
                break;
            }
            idx[d] = 0;
        }
    }
    return true;
}

std::vector<float> reduce_reference(const std::vector<int64_t>& shape,
                                    const std::vector<float>& in,
                                    const std::vector<int64_t>& axes,
                                    ReduceType type, bool keepdims);

/// Run the reduce on a channel-last view whose dense twin carries `shape`
/// ([N, C, spatial...]) and `axes` in that order; the results must agree
/// element for element in logical order.
void check_reduce_layout(const std::vector<int64_t>& shape,
                         ReduceType type, const std::vector<int64_t>& axes,
                         bool keepdims)
{
    const uint64_t seed = static_cast<uint64_t>(
        100 + (axes.empty() ? 0 : axes.front()) * 7 + (keepdims ? 1 : 0) +
        static_cast<int>(type) * 31 + axes.size() * 17);
    auto [in_vec, in_channel_first] = test::make_random_tensor(shape, -2.0f, 2.0f, seed);
    (void)in_vec;

    const int64_t rank = static_cast<int64_t>(shape.size());
    const TensorLayout cl_layout =
        (rank == 5) ? TensorLayout::NDHWC : TensorLayout::NHWC;
    std::vector<float> cl_buf;
    auto in_cl = to_layout(in_channel_first, cl_layout, cl_buf);

    // Channel-last axis for a dense one: N stays, C becomes the last axis, and
    // a spatial axis shifts down by one.
    const auto to_cl_axis = [&](int64_t a) {
        const int64_t ax = a < 0 ? a + rank : a;
        if (ax == 0) { return int64_t(0); }
        if (ax == 1) { return rank - 1; }
        return ax - 1;
    };
    std::vector<int64_t> cl_axes;
    for (const int64_t a : axes) { cl_axes.push_back(to_cl_axis(a)); }

    ReduceAttributes attrs;
    attrs.type = type;
    attrs.axes = std::span<const int64_t>(cl_axes.data(), cl_axes.size());
    attrs.keepdims = keepdims;

    const TensorDesc cl_in[] = {in_cl.desc()};
    auto cl_desc = reduce_desc(attrs, cl_in);
    // A rank-preserving output stays channel-last; a rank-dropping one is Dense.
    NNOPS_EXPECT_EQ(cl_desc[0].layout, keepdims ? cl_layout : TensorLayout::Dense);

    std::vector<char> out_buf(static_cast<size_t>(cl_desc[0].storage_bytes()));
    auto out_cl = test::make_packed(cl_desc[0], out_buf.data());
    const TensorView cl_ins[] = {in_cl};
    reduce_run(attrs, out_cl, cl_ins);

    // Reference over the channel-last logical dims: the physical buffer of an
    // NHWC/NDHWC plane *is* row-major in that order.
    const std::vector<int64_t> cl_shape(in_cl.shape(), in_cl.shape() + rank);
    auto ref_buf = reduce_reference(cl_shape, cl_buf, cl_axes, type, keepdims);
    std::vector<int64_t> ref_dims;
    for (int64_t d = 0; d < rank; ++d) {
        bool reduced = false;
        for (const int64_t a : cl_axes) { reduced = reduced || (a == d); }
        if (reduced && !keepdims) { continue; }
        ref_dims.push_back(reduced ? int64_t(1) : cl_shape[static_cast<size_t>(d)]);
    }
    TensorView ref_view(std::span<const int64_t>(ref_dims.data(), ref_dims.size()),
                        DataType::f32, ref_buf.data(),
                        keepdims ? cl_layout : TensorLayout::Dense);

    NNOPS_EXPECT_TRUE(same_logical_f32(out_cl, ref_view));
}

void check_reduce_layout(const std::vector<int64_t>& shape,
                         ReduceType type, int64_t axis, bool keepdims)
{
    check_reduce_layout(shape, type, std::vector<int64_t>{axis}, keepdims);
}

/// Scalar reference for a multi-axis reduce over a row-major f32 buffer.
std::vector<float> reduce_reference(const std::vector<int64_t>& shape,
                                    const std::vector<float>& in,
                                    const std::vector<int64_t>& axes,
                                    ReduceType type, bool keepdims)
{
    const int64_t rank = static_cast<int64_t>(shape.size());
    bool reduced[8] = {};
    for (int64_t a : axes) {
        reduced[a < 0 ? a + rank : a] = true;
    }

    int64_t out_rank = 0;
    for (int64_t d = 0; d < rank; ++d) {
        if (keepdims || !reduced[d]) { ++out_rank; }
    }
    std::vector<int64_t> out_shape(static_cast<size_t>(out_rank), 1);
    for (int64_t d = 0, o = 0; d < rank; ++d) {
        if (!reduced[d]) {
            out_shape[static_cast<size_t>(keepdims ? d : o++)] = shape[static_cast<size_t>(d)];
        }
    }
    int64_t out_n = 1;
    for (int64_t v : out_shape) { out_n *= v; }

    std::vector<float> out(static_cast<size_t>(out_n), 0.0f);
    std::vector<int64_t> idx(static_cast<size_t>(rank), 0);
    std::vector<int64_t> count(static_cast<size_t>(out_n), 0);

    const int64_t total = [&]() {
        int64_t n = 1;
        for (int64_t v : shape) { n *= v; }
        return n;
    }();

    for (int64_t flat = 0; flat < total; ++flat) {
        // Map the input index to the output index: the non-reduced axes, in
        // logical order, row-major.
        int64_t out_flat = 0;
        int64_t stride = 1;
        int64_t o = out_rank - 1;
        for (int64_t d = rank - 1; d >= 0; --d) {
            if (reduced[d]) { continue; }
            out_flat += idx[static_cast<size_t>(d)] * stride;
            const int64_t od = keepdims ? d : o--;
            stride *= out_shape[static_cast<size_t>(od)];
        }

        const float x = in[static_cast<size_t>(flat)];
        if (count[static_cast<size_t>(out_flat)] == 0) {
            out[static_cast<size_t>(out_flat)] = x;
        } else if (type == ReduceType::Sum || type == ReduceType::Mean) {
            out[static_cast<size_t>(out_flat)] += x;
        } else if (type == ReduceType::Max) {
            if (x > out[static_cast<size_t>(out_flat)]) {
                out[static_cast<size_t>(out_flat)] = x;
            }
        } else if (type == ReduceType::Min) {
            if (x < out[static_cast<size_t>(out_flat)]) {
                out[static_cast<size_t>(out_flat)] = x;
            }
        }
        ++count[static_cast<size_t>(out_flat)];

        for (int64_t d = rank - 1; d >= 0; --d) {
            if (++idx[static_cast<size_t>(d)] < shape[static_cast<size_t>(d)]) {
                break;
            }
            idx[static_cast<size_t>(d)] = 0;
        }
    }

    if (type == ReduceType::Mean) {
        for (int64_t i = 0; i < out_n; ++i) {
            out[static_cast<size_t>(i)] /= static_cast<float>(count[static_cast<size_t>(i)]);
        }
    }
    return out;
}

}  // anonymous namespace

NNOPS_TEST(reduce_nhwc_axis_c_sum) {
    // Hand-checked: C is the last axis and contiguous in NHWC, so this is the
    // SIMD row path.
    const int64_t N = 1, C = 4, H = 1, W = 3;
    float in_channel_first_data[] = {
        1.0f, 2.0f, 3.0f,        // c=0
        10.0f, 20.0f, 30.0f,     // c=1
        100.0f, 200.0f, 300.0f,  // c=2
        -1.0f, -2.0f, -3.0f,     // c=3
    };
    const int64_t shape[] = {N, C, H, W};
    TensorView in_channel_first(shape, DataType::f32, in_channel_first_data);

    std::vector<float> cl_buf;
    auto in_cl = to_layout(in_channel_first, TensorLayout::NHWC, cl_buf);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Sum;
    attrs.axes = {3};  // C is the last axis

    const TensorDesc in_desc[] = {in_cl.desc()};
    auto descs = reduce_desc(attrs, in_desc);
    NNOPS_EXPECT_EQ(descs[0].rank, 3);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {in_cl};
    reduce_run(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_buf[0], 1.0f + 10.0f + 100.0f - 1.0f, 1e-4f);
    NNOPS_EXPECT_NEAR(out_buf[1], 2.0f + 20.0f + 200.0f - 2.0f, 1e-4f);
    NNOPS_EXPECT_NEAR(out_buf[2], 3.0f + 30.0f + 300.0f - 3.0f, 1e-4f);
}

NNOPS_TEST(reduce_nhwc_axis_c_keepdims) {
    check_reduce_layout({2, 5, 3, 4}, ReduceType::Sum, 1, true);
    check_reduce_layout({2, 5, 3, 4}, ReduceType::Mean, 1, true);
}

NNOPS_TEST(reduce_nhwc_all_axes) {
    const std::vector<int64_t> shape = {2, 4, 3, 5};
    const ReduceType types[] = {ReduceType::Sum, ReduceType::Max,
                                ReduceType::Min, ReduceType::Mean};
    for (const auto type : types) {
        for (int64_t axis = 0; axis < 4; ++axis) {
            check_reduce_layout(shape, type, axis, false);
            check_reduce_layout(shape, type, axis, true);
        }
        check_reduce_layout(shape, type, -1, false);
    }
}

NNOPS_TEST(reduce_ndhwc_all_axes) {
    const std::vector<int64_t> shape = {2, 3, 2, 3, 4};
    const ReduceType types[] = {ReduceType::Sum, ReduceType::Max, ReduceType::Mean};
    for (const auto type : types) {
        for (int64_t axis = 0; axis < 5; ++axis) {
            check_reduce_layout(shape, type, axis, false);
            check_reduce_layout(shape, type, axis, true);
        }
    }
}

// ============================================================
// f16 tests — SIMD path
// ============================================================

NNOPS_TEST(reduce_random_f16) {
    auto [f32_vec, _f32] = test::make_random_tensor({5, 10}, -2.0f, 2.0f, 888);
    auto f16_vec = test::f32_to_f16(f32_vec);

    const int64_t shape[] = {5, 10};
    TensorView input(shape, DataType::f16, f16_vec.data());

    struct TestCase { ReduceType type; };
    TestCase cases[] = {
        {ReduceType::Sum}, {ReduceType::Max},
        {ReduceType::Min}, {ReduceType::Mean},
    };

    for (const auto& tc : cases) {
        ReduceAttributes attrs;
        attrs.type = tc.type;
        attrs.axes = {1};

        auto d = input.desc();
        const TensorDesc arr[] = {d};
        auto descs = reduce_desc(attrs, arr);

        NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);

        std::vector<nnops::backend::cpu::half> out_buf(static_cast<size_t>(descs[0].numel()));
        auto output = test::make_channel_first(descs[0], out_buf.data());
        const TensorView ins[] = {input};
        reduce_run(attrs, output, ins);

        for (int r = 0; r < 5; ++r) {
            float expected = 0.0f;
            switch (tc.type) {
            case ReduceType::Sum:
            case ReduceType::Mean:
                expected = 0.0f;
                for (int c = 0; c < 10; ++c) {
                    expected += f32_vec[static_cast<size_t>(r * 10 + c)];
                }
                if (tc.type == ReduceType::Mean) { expected /= 10.0f; }
                break;
            case ReduceType::Max:
                expected = -std::numeric_limits<float>::infinity();
                for (int c = 0; c < 10; ++c) {
                    if (f32_vec[static_cast<size_t>(r * 10 + c)] > expected) {
                        expected = f32_vec[static_cast<size_t>(r * 10 + c)];
                    }
                }
                break;
            case ReduceType::Min:
                expected = std::numeric_limits<float>::infinity();
                for (int c = 0; c < 10; ++c) {
                    if (f32_vec[static_cast<size_t>(r * 10 + c)] < expected) {
                        expected = f32_vec[static_cast<size_t>(r * 10 + c)];
                    }
                }
                break;
            }
            float result = simd::s_load(&out_buf[static_cast<size_t>(r)]);
            NNOPS_EXPECT_TRUE(std::isfinite(result));
            NNOPS_EXPECT_NEAR(result, expected, 5e-2f);
        }
    }
}

// ============================================================
// Multi-axis tests
// ============================================================

namespace {

/// Run one multi-axis reduce and compare it against the scalar reference.
void check_reduce_multi(const std::vector<int64_t>& shape,
                        const std::vector<float>& in_vec,
                        const TensorView& input,
                        const std::vector<int64_t>& axes,
                        ReduceType type, bool keepdims)
{
    ReduceAttributes attrs;
    attrs.type = type;
    attrs.axes = std::span<const int64_t>(axes.data(), axes.size());
    attrs.keepdims = keepdims;

    const TensorDesc in_desc[] = {input.desc()};
    auto descs = reduce_desc(attrs, in_desc);
    std::vector<float> out(static_cast<size_t>(descs[0].numel()));
    auto output = test::make_channel_first(descs[0], out.data());
    const TensorView ins[] = {input};
    NNOPS_EXPECT_EQ(reduce_run(attrs, output, ins), Status::ok);

    const auto expected = reduce_reference(shape, in_vec, axes, type, keepdims);
    NNOPS_EXPECT_EQ(out.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        NNOPS_EXPECT_NEAR(out[i], expected[i], 1e-4f);
    }
}

}  // anonymous namespace

NNOPS_TEST(reduce_multi_axis_subsets) {
    // Every non-empty subset of the four axes, keepdims on and off, all types.
    const std::vector<int64_t> shape = {2, 3, 4, 5};
    auto [in_vec, input] = test::make_random_tensor(shape, -3.0f, 3.0f, 4242);

    const ReduceType types[] = {ReduceType::Sum, ReduceType::Min,
                                ReduceType::Max, ReduceType::Mean};
    for (const auto type : types) {
        for (int mask = 1; mask < 16; ++mask) {
            std::vector<int64_t> axes;
            for (int d = 0; d < 4; ++d) {
                if (mask & (1 << d)) { axes.push_back(d); }
            }
            for (const bool keepdims : {false, true}) {
                check_reduce_multi(shape, in_vec, input, axes, type, keepdims);
            }
        }
    }
}

NNOPS_TEST(reduce_multi_negative_axes) {
    const std::vector<int64_t> shape = {2, 3, 4, 5};
    auto [in_vec, input] = test::make_random_tensor(shape, -2.0f, 2.0f, 5150);
    check_reduce_multi(shape, in_vec, input, {-1, -2}, ReduceType::Sum, false);
    check_reduce_multi(shape, in_vec, input, {-1, -2}, ReduceType::Mean, true);
    check_reduce_multi(shape, in_vec, input, {0, -1}, ReduceType::Max, false);
}

NNOPS_TEST(reduce_multi_output_shape) {
    const int64_t shape[] = {2, 3, 4, 5};
    TensorView input(shape, DataType::f32, nullptr);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Sum;
    attrs.axes = {0, 2};
    attrs.keepdims = false;
    ReduceAttributes& oattrs = attrs;

    const TensorDesc arr[] = {input.desc()};
    auto descs = reduce_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(3));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(5));

    oattrs.keepdims = true;
    auto kept = reduce_desc(attrs, arr);
    NNOPS_EXPECT_EQ(kept[0].rank, int64_t(4));
    NNOPS_EXPECT_EQ(kept[0].dims[0], int64_t(1));
    NNOPS_EXPECT_EQ(kept[0].dims[1], int64_t(3));
    NNOPS_EXPECT_EQ(kept[0].dims[2], int64_t(1));
    NNOPS_EXPECT_EQ(kept[0].dims[3], int64_t(5));

    // Empty axes means all axes.
    oattrs.axes.clear();
    oattrs.keepdims = false;
    auto all = reduce_desc(attrs, arr);
    NNOPS_EXPECT_EQ(all[0].rank, int64_t(0));
    NNOPS_EXPECT_EQ(all[0].numel(), int64_t(1));

    // ... unless noop_with_empty_axes copies the input through.
    oattrs.noop_with_empty_axes = true;
    auto copy = reduce_desc(attrs, arr);
    NNOPS_EXPECT_EQ(copy[0].rank, int64_t(4));
    for (int64_t d = 0; d < 4; ++d) {
        NNOPS_EXPECT_EQ(copy[0].dims[static_cast<size_t>(d)],
                        int64_t(shape[d]));
    }
}

NNOPS_TEST(reduce_multi) {
    const std::vector<int64_t> shape = {2, 4, 3, 5};
    const ReduceType types[] = {ReduceType::Sum, ReduceType::Max,
                                ReduceType::Min, ReduceType::Mean};
    const std::vector<std::vector<int64_t>> axis_sets = {
        {0, 1}, {0, 2}, {1, 2}, {0, 1, 2}, {1, 3}, {0, 1, 2, 3},
    };
    for (const auto type : types) {
        for (const auto& axes : axis_sets) {
            check_reduce_layout(shape, type, axes, false);
            check_reduce_layout(shape, type, axes, true);
        }
    }
}

NNOPS_TEST(reduce_multi_f16) {
    const std::vector<int64_t> shape = {2, 3, 4};
    auto [f32_vec, _f32] = test::make_random_tensor(shape, -2.0f, 2.0f, 7777);
    auto f16_vec = test::f32_to_f16(f32_vec);

    const int64_t in_shape[] = {2, 3, 4};
    TensorView input_t(in_shape, DataType::f16, f16_vec.data());

    const std::vector<int64_t> axes = {0, 2};
    ReduceAttributes attrs;
    attrs.type = ReduceType::Mean;
    attrs.axes = std::span<const int64_t>(axes.data(), axes.size());

    const TensorDesc in_desc[] = {input_t.desc()};
    auto descs = reduce_desc(attrs, in_desc);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);

    std::vector<nnops::backend::cpu::half> out_buf(
        static_cast<size_t>(descs[0].numel()));
    auto output = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {input_t};
    NNOPS_EXPECT_EQ(reduce_run(attrs, output, ins), Status::ok);

    const auto expected = reduce_reference(shape, f32_vec, axes,
                                           ReduceType::Mean, false);
    for (size_t i = 0; i < expected.size(); ++i) {
        NNOPS_EXPECT_NEAR(simd::s_load(&out_buf[i]), expected[i], 5e-2f);
    }
}

NNOPS_TEST(reduce_multi_noop_empty_axes) {
    auto [in_vec, input] = test::make_random_tensor({2, 3}, -1.0f, 1.0f, 31337);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Sum;
    attrs.noop_with_empty_axes = true;

    const TensorDesc arr[] = {input.desc()};
    auto descs = reduce_desc(attrs, arr);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));

    std::vector<float> out(static_cast<size_t>(descs[0].numel()));
    auto output = test::make_channel_first(descs[0], out.data());
    const TensorView ins[] = {input};
    NNOPS_EXPECT_EQ(reduce_run(attrs, output, ins), Status::ok);
    for (size_t i = 0; i < in_vec.size(); ++i) {
        NNOPS_EXPECT_EQ(out[i], in_vec[i]);
    }
}

NNOPS_TEST(reduce_noop_empty_axes) {
    auto [in_vec, cf] = test::make_random_tensor({2, 4, 3, 5}, -1.0f, 1.0f, 1234);
    std::vector<float> cl_buf;
    auto cl = to_layout(cf, TensorLayout::NHWC, cl_buf);

    ReduceAttributes attrs;
    attrs.type = ReduceType::Mean;
    attrs.noop_with_empty_axes = true;

    const TensorDesc d[] = {cl.desc()};
    auto descs = reduce_desc(attrs, d);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(4));
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::NHWC);

    std::vector<char> out_buf(descs[0].storage_bytes());
    auto out = test::make_packed(descs[0], out_buf.data());
    const TensorView ins[] = {cl};
    NNOPS_EXPECT_EQ(reduce_run(attrs, out, ins), Status::ok);
    NNOPS_EXPECT_TRUE(same_logical_f32(out, cl));
}

NNOPS_TEST(reduce_multi_invalid_axes) {
    auto [in_vec, input] = test::make_random_tensor({2, 3, 4}, -1.0f, 1.0f, 909);

    const std::vector<std::vector<int64_t>> bad = {
        {3}, {0, 3}, {-4}, {1, 1}, {0, 2, 0},
    };
    for (const auto& axes : bad) {
        ReduceAttributes attrs;
        attrs.type = ReduceType::Sum;
        attrs.axes = std::span<const int64_t>(axes.data(), axes.size());

        const TensorDesc arr[] = {input.desc()};
        auto descs = reduce_desc(attrs, arr);
        std::vector<float> out(static_cast<size_t>(descs[0].numel()));
        auto output = test::make_channel_first(descs[0], out.data());
        const TensorView ins[] = {input};
        NNOPS_EXPECT_EQ(reduce_run(attrs, output, ins), Status::invalid_argument);
    }
}

// ============================================================
// Graph-support reduce types (Prod / L1 / L2 / SumSq / LogSum / LogSumExp)
// and the `coeff` multiplier.
// ============================================================

namespace {

/// Scalar reference for a drop-keepdims reduce, collecting each output's
/// values so LogSumExp and the log/sqrt post-steps match the operator's rule.
std::vector<float> reduce_reference_pos(const std::vector<int64_t>& shape,
                                        const std::vector<float>& in,
                                        const std::vector<int64_t>& axes,
                                        ReduceType type, float coeff)
{
    const int64_t rank = static_cast<int64_t>(shape.size());
    bool reduced[8] = {};
    for (int64_t a : axes) {
        reduced[a < 0 ? a + rank : a] = true;
    }
    std::vector<int64_t> out_shape;
    for (int64_t d = 0; d < rank; ++d) {
        if (!reduced[d]) {
            out_shape.push_back(shape[static_cast<size_t>(d)]);
        }
    }
    int64_t out_n = 1;
    for (int64_t v : out_shape) {
        out_n *= v;
    }
    std::vector<std::vector<float>> groups(static_cast<size_t>(out_n));

    int64_t total = 1;
    for (int64_t v : shape) {
        total *= v;
    }
    std::vector<int64_t> idx(static_cast<size_t>(rank), 0);
    for (int64_t flat = 0; flat < total; ++flat) {
        int64_t out_flat = 0;
        int64_t stride = 1;
        int64_t od = static_cast<int64_t>(out_shape.size()) - 1;
        for (int64_t d = rank - 1; d >= 0; --d) {
            if (reduced[d]) {
                continue;
            }
            out_flat += idx[static_cast<size_t>(d)] * stride;
            stride *= out_shape[static_cast<size_t>(od--)];
        }
        groups[static_cast<size_t>(out_flat)].push_back(in[static_cast<size_t>(flat)]);
        for (int64_t d = rank - 1; d >= 0; --d) {
            if (++idx[static_cast<size_t>(d)] < shape[static_cast<size_t>(d)]) {
                break;
            }
            idx[static_cast<size_t>(d)] = 0;
        }
    }

    std::vector<float> out(static_cast<size_t>(out_n), 0.0f);
    for (int64_t i = 0; i < out_n; ++i) {
        const auto& g = groups[static_cast<size_t>(i)];
        const float n = static_cast<float>(g.size());
        float r = 0.0f;
        switch (type) {
        case ReduceType::Sum: {
            float s = 0.0f;
            for (float v : g) { s += v; }
            r = s;
            break;
        }
        case ReduceType::Mean: {
            float s = 0.0f;
            for (float v : g) { s += v; }
            r = s / n;
            break;
        }
        case ReduceType::Max: {
            float m = g.empty() ? 0.0f : g[0];
            for (float v : g) { if (v > m) { m = v; } }
            r = m;
            break;
        }
        case ReduceType::Min: {
            float m = g.empty() ? 0.0f : g[0];
            for (float v : g) { if (v < m) { m = v; } }
            r = m;
            break;
        }
        case ReduceType::Prod: {
            float p = 1.0f;
            for (float v : g) { p *= v; }
            r = p;
            break;
        }
        case ReduceType::L1: {
            float s = 0.0f;
            for (float v : g) { s += std::fabs(v); }
            r = s;
            break;
        }
        case ReduceType::SumSq: {
            float s = 0.0f;
            for (float v : g) { s += v * v; }
            r = s;
            break;
        }
        case ReduceType::L2: {
            float s = 0.0f;
            for (float v : g) { s += v * v; }
            r = std::sqrt(s);
            break;
        }
        case ReduceType::LogSum: {
            float s = 0.0f;
            for (float v : g) { s += v; }
            r = std::log(s);
            break;
        }
        case ReduceType::LogSumExp: {
            float m = g.empty() ? 0.0f : g[0];
            for (float v : g) { if (v > m) { m = v; } }
            float s = 0.0f;
            for (float v : g) { s += std::exp(v - m); }
            r = m + std::log(s);
            break;
        }
        }
        out[static_cast<size_t>(i)] = (coeff != 1.0f) ? r * coeff : r;
    }
    return out;
}

void check_reduce_new(const std::vector<int64_t>& shape, const std::vector<int64_t>& axes,
                      ReduceType type, float coeff = 1.0f)
{
    const uint64_t seed = 7000 + static_cast<int>(type) * 13 + axes.size() * 7 + shape.size();
    auto [in_vec, input] = test::make_random_tensor(shape, 0.3f, 1.8f, seed);

    ReduceAttributes attrs;
    attrs.type = type;
    attrs.axes = std::span<const int64_t>(axes.data(), axes.size());
    attrs.coeff = coeff;

    const TensorDesc arr[] = {input.desc()};
    auto descs = reduce_desc(attrs, arr);
    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
    auto output = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {input};
    NNOPS_EXPECT_TRUE(is_ok(reduce_run(attrs, output, ins)));

    const auto ref = reduce_reference_pos(shape, in_vec, axes, type, coeff);
    NNOPS_EXPECT_EQ(ref.size(), out_buf.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        const float tol = 1e-4f * std::max(1.0f, std::fabs(ref[i]));
        NNOPS_EXPECT_NEAR(out_buf[i], ref[i], tol);
    }
}

}  // anonymous namespace

NNOPS_TEST(reduce_graph_support_types) {
    const ReduceType types[] = {
        ReduceType::Prod, ReduceType::L1, ReduceType::L2,
        ReduceType::SumSq, ReduceType::LogSum, ReduceType::LogSumExp,
    };
    for (const ReduceType type : types) {
        check_reduce_new({5}, {0}, type);          // 1D all axes
        check_reduce_new({3, 4}, {1}, type);       // last axis, contiguous row
        check_reduce_new({3, 4}, {0}, type);       // strided / inner-contiguous
        check_reduce_new({2, 3, 4}, {1}, type);    // middle axis, inner-contiguous
        check_reduce_new({2, 3, 4}, {0, 2}, type); // multi-axis, odometer
        check_reduce_new({2, 3, 4}, {1, 2}, type); // dense run + kept tail
        check_reduce_new({2, 3, 4}, {0, 1}, type); // dense run, kept tail after
    }
}

NNOPS_TEST(reduce_coeff) {
    const ReduceType types[] = {
        ReduceType::Sum, ReduceType::Mean, ReduceType::Max, ReduceType::Min,
        ReduceType::Prod, ReduceType::L1, ReduceType::L2, ReduceType::LogSum,
        ReduceType::LogSumExp,
    };
    for (const ReduceType type : types) {
        check_reduce_new({3, 4}, {1}, type, 2.5f);
        check_reduce_new({2, 3, 4}, {0, 2}, type, 0.5f);
    }
}

NNOPS_TEST(reduce_graph_support_nhwc) {
    // Positive NHWC plane -> reduce over C (the last axis, contiguous).
    const int64_t N = 1, C = 3, H = 2, W = 2;
    std::vector<float> dense(static_cast<size_t>(N * C * H * W));
    for (size_t i = 0; i < dense.size(); ++i) {
        dense[i] = 0.25f + 0.1f * static_cast<float>(i);
    }
    const int64_t shape[] = {N, C, H, W};
    TensorView cf(shape, DataType::f32, dense.data());
    std::vector<float> cl_buf;
    auto cl = to_layout(cf, TensorLayout::NHWC, cl_buf);
    const int64_t cl_shape[] = {N, H, W, C};

    for (const ReduceType type : {ReduceType::Prod, ReduceType::L2,
                                  ReduceType::SumSq, ReduceType::LogSumExp}) {
        ReduceAttributes attrs;
        attrs.type = type;
        attrs.axes = {3};
        const TensorDesc in_desc[] = {cl.desc()};
        auto descs = reduce_desc(attrs, in_desc);
        std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()));
        auto output = test::make_channel_first(descs[0], out_buf.data());
        const TensorView ins[] = {cl};
        NNOPS_EXPECT_TRUE(is_ok(reduce_run(attrs, output, ins)));

        const std::vector<int64_t> ref_shape(cl_shape, cl_shape + 4);
        const auto ref = reduce_reference_pos(ref_shape, cl_buf, {3}, type, 1.0f);
        NNOPS_EXPECT_EQ(ref.size(), out_buf.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            NNOPS_EXPECT_NEAR(out_buf[i], ref[i], 1e-4f * std::max(1.0f, std::fabs(ref[i])));
        }
    }
}

NNOPS_TEST(reduce_graph_support_f16) {
    auto [f32_vec, _f32] = test::make_random_tensor({5, 10}, 0.2f, 1.8f, 888);
    auto f16_vec = test::f32_to_f16(f32_vec);

    const int64_t shape[] = {5, 10};
    TensorView input(shape, DataType::f16, f16_vec.data());

    for (const ReduceType type : {ReduceType::Prod, ReduceType::L2,
                                  ReduceType::LogSumExp}) {
        ReduceAttributes attrs;
        attrs.type = type;
        attrs.axes = {1};

        const TensorDesc arr[] = {input.desc()};
        auto descs = reduce_desc(attrs, arr);
        std::vector<nnops::backend::cpu::half> out_buf(
            static_cast<size_t>(descs[0].numel()));
        auto output = test::make_channel_first(descs[0], out_buf.data());
        const TensorView ins[] = {input};
        NNOPS_EXPECT_TRUE(is_ok(reduce_run(attrs, output, ins)));

        const auto ref = reduce_reference_pos({5, 10}, f32_vec, {1}, type, 1.0f);
        for (size_t i = 0; i < ref.size(); ++i) {
            const float tol = 5e-2f * std::max(1.0f, std::fabs(ref[i]));
            NNOPS_EXPECT_NEAR(simd::s_load(&out_buf[i]), ref[i], tol);
        }
    }
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_general_test_reduce_cpp {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::cg;


NNOPS_TEST(cuda_reduce_axes) {
    const std::vector<std::vector<int64_t>> shapes = {{6, 5}, {3, 4, 5}, {2, 3, 4, 5}};
    for (const auto& shape : shapes) {
        for (int64_t axis = 0; axis < static_cast<int64_t>(shape.size()); ++axis) {
            for (ReduceType type : {ReduceType::Sum, ReduceType::Mean, ReduceType::Max,
                                    ReduceType::Min}) {
                for (bool keepdims : {false, true}) {
                    HostTensor a =
                        make_host_random(shape, DataType::f32, false, 300 + axis, -1.0f, 1.0f);
                    ReduceAttributes attrs;
                    attrs.type = type;
                    attrs.axes.push_back(axis);
                    attrs.keepdims = keepdims;
                    char what[96];
                    std::snprintf(what, sizeof(what), "reduce r%lld ax%lld t%d kd%d",
                                  static_cast<long long>(shape.size()),
                                  static_cast<long long>(axis), static_cast<int>(type),
                                  keepdims ? 1 : 0);
                    cg_check(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return reduce_output_desc(at, d, o); },
                                      [](auto& a, auto o, auto i, auto& c) {
                                          return reduce(a, o[0], i[0], c);
                                      }), {&a}, 4e-6,
                          what);
                }
            }
        }
    }

    // More than one axis: a consecutive run that is contiguous in memory
    // collapses into one reduction (a global spatial mean). The last case is
    // the NHWC pool whose channel axis stays behind the run.
    const struct {
        std::vector<int64_t> shape;
        std::vector<int64_t> axes;
        TensorLayout layout;
    } multi[] = {
        {{2, 3, 4, 5}, {2, 3}, TensorLayout::Dense},
        {{2, 3, 4, 5}, {1, 2}, TensorLayout::Dense},
        {{2, 3, 4, 5}, {1, 2, 3}, TensorLayout::Dense},
        {{4, 7, 7, 16}, {1, 2}, TensorLayout::NHWC},
    };
    for (const auto& mcase : multi) {
        for (ReduceType type : {ReduceType::Sum, ReduceType::Mean}) {
            for (bool keepdims : {false, true}) {
                HostTensor a = make_host_random(mcase.shape, DataType::f32, false, 317, -1.0f,
                                                1.0f, mcase.layout);
                ReduceAttributes attrs;
                attrs.type = type;
                attrs.axes = mcase.axes;
                attrs.keepdims = keepdims;
                char what[96];
                std::snprintf(what, sizeof(what), "reduce multi ax%lld r%lld kd%d",
                              static_cast<long long>(mcase.axes.size()),
                              static_cast<long long>(mcase.shape.size()), keepdims ? 1 : 0);
                cg_check(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return reduce_output_desc(at, d, o); },
                                  [](auto& a, auto o, auto i, auto& c) {
                                      return reduce(a, o[0], i[0], c);
                                  }), {&a}, 4e-6,
                      what);
            }
        }
    }

    // The empty axis list means every axis.
    {
        HostTensor a = make_host_random(std::vector<int64_t>{2, 3, 4}, DataType::f32, false, 319,
                                        -1.0f, 1.0f);
        ReduceAttributes attrs;
        attrs.type = ReduceType::Mean;
        attrs.keepdims = true;
        cg_check(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return reduce_output_desc(at, d, o); },
                          [](auto& a, auto o, auto i, auto& c) {
                              return reduce(a, o[0], i[0], c);
                          }), {&a}, 4e-6, "reduce all axes");
    }

    // A padded pitch and f16 exercise the row-stride and half paths.
    HostTensor h = make_host_random(std::vector<int64_t>{4, 33}, DataType::f16, true, 311, -1.0f,
                                    1.0f);
    for (ReduceType type : {ReduceType::Sum, ReduceType::Max}) {
        ReduceAttributes attrs;
        attrs.type = type;
        attrs.axes.push_back(-1);
        cg_check(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return reduce_output_desc(at, d, o); },
                          [](auto& a, auto o, auto i, auto& c) {
                              return reduce(a, o[0], i[0], c);
                          }), {&h}, 2e-3, "reduce f16");
    }
}

}  // namespace cuda_merged_general_test_reduce_cpp
#endif  // NNOPS_HAS_CUDA


#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_general_test_reduce_graph {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::cg;

NNOPS_TEST(cuda_reduce_graph_support_types_and_coeff) {
    const ReduceType types[] = {ReduceType::Prod, ReduceType::L1, ReduceType::L2,
                                ReduceType::SumSq, ReduceType::LogSum,
                                ReduceType::LogSumExp};
    for (const auto& shape : {std::vector<int64_t>{5, 7}, std::vector<int64_t>{3, 4, 5}}) {
        for (ReduceType type : types) {
            for (float coeff : {1.0f, 2.5f, -1.0f}) {
                HostTensor a = make_host_random(shape, DataType::f32, false, 501, 0.2f, 1.8f);
                for (int64_t axis = 0; axis < static_cast<int64_t>(shape.size()); ++axis) {
                    ReduceAttributes attrs;
                    attrs.type = type;
                    attrs.axes.push_back(axis);
                    attrs.coeff = coeff;
                    char what[96];
                    std::snprintf(what, sizeof(what), "reduce graph t%d r%lld ax%lld c%.1f",
                                  static_cast<int>(type),
                                  static_cast<long long>(shape.size()),
                                  static_cast<long long>(axis), coeff);
                    cg_check(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return reduce_output_desc(at, d, o); },
                                      [](auto& a, auto o, auto i, auto& c) {
                                          return reduce(a, o[0], i[0], c);
                                      }), {&a}, 1e-4, what);
                }
            }
        }
    }
    // f16 row and the empty reduced axis's identity values.
    HostTensor h = make_host_random(std::vector<int64_t>{4, 9}, DataType::f16, false, 503,
                                    0.2f, 1.8f);
    for (ReduceType type : types) {
        ReduceAttributes attrs;
        attrs.type = type;
        attrs.axes.push_back(1);
        attrs.coeff = 0.5f;
        cg_check(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return reduce_output_desc(at, d, o); },
                          [](auto& a, auto o, auto i, auto& c) { return reduce(a, o[0], i[0], c); }),
                 {&h}, 2e-2, "reduce graph f16");
    }
}

}  // namespace cuda_merged_general_test_reduce_graph
#endif
