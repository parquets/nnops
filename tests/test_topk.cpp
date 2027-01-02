/// @file test_topk.cpp
/// @brief TopK on the CPU and CUDA backends: values and indices along an axis.
///
/// Each hand-checked case spells out the values it expects and where they come
/// from; the random cases rebuild the answer by sorting. Covers k, negative-axis
/// wrap, sorted and unsorted, and the (Values, Indices) outputs.

#include "nnops/ops/topk.hpp"
#include "common/test_harness.hpp"
#include "common/random_tensor.hpp"
#include "common/compare.hpp"
#include "common/test_helpers.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_test_helper.hpp"
#include "nnops/nnops.hpp"
#include "nnops/ops/cast.hpp"   // not in the umbrella header
#include "nnops/ops/cumsum.hpp" // ditto
#include "nnops/ops/reduce.hpp"
#include "nnops/ops/softmax.hpp"
#include "nnops/ops/pool1d.hpp" // not in the umbrella header
#include <cmath>
#include <stdexcept>
#include <string>
#include "common/cuda_general_helpers.hpp"

using namespace nnops;

namespace {

/// Two-output TopK over the free functions; the descriptor query returns the
/// {values, indices} pair the test bodies index.
std::vector<TensorDesc> topk_desc(const TopKAttributes& attrs,
                                  std::span<const TensorDesc> inputs)
{
    TensorDesc values, indices;
    if (!is_ok(topk_output_desc(attrs, inputs, values, indices))) {
        return {};
    }
    return {values, indices};
}

Status topk_run(const TopKAttributes& attrs, std::span<TensorView> outs,
                std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return topk(attrs, outs[0], outs[1], inputs[0], ctx);
}

}  // namespace

// ============================================================
// Hand-verified tests
// ============================================================

NNOPS_TEST(topk_1d_max_basic) {
    const int64_t shape[] = {6};
    float data[] = {3.0f, 1.0f, 7.0f, 2.0f, 9.0f, 5.0f};
    float val_buf[3] = {};
    int64_t idx_buf[3] = {-1, -1, -1};

    TensorView in(shape, DataType::f32, data);

    TopKAttributes attrs;
    attrs.type = TopKType::Max;
    attrs.axis = 0;
    attrs.k = 3;
    attrs.sorted = true;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = topk_desc(attrs, desc_arr);

    // Values output
    NNOPS_EXPECT_EQ(descs[0].rank, 1);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 3);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    // Indices output
    NNOPS_EXPECT_EQ(descs[1].rank, 1);
    NNOPS_EXPECT_EQ(descs[1].dims[0], 3);
    NNOPS_EXPECT_EQ(descs[1].dtype, DataType::s64);

    auto val_out = test::make_channel_first(descs[0], val_buf);
    auto idx_out = test::make_channel_first(descs[1], idx_buf);
    TensorView outs[] = {val_out, idx_out};
    const TensorView ins[] = {in};
    topk_run(attrs, outs, ins);

    // Sorted descending: 9, 7, 5
    NNOPS_EXPECT_NEAR(val_buf[0], 9.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(val_buf[1], 7.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(val_buf[2], 5.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[0], 4);  // 9 at index 4
    NNOPS_EXPECT_EQ(idx_buf[1], 2);  // 7 at index 2
    NNOPS_EXPECT_EQ(idx_buf[2], 5);  // 5 at index 5
}

NNOPS_TEST(topk_1d_min_basic) {
    const int64_t shape[] = {6};
    float data[] = {3.0f, 1.0f, 7.0f, 2.0f, 9.0f, 5.0f};
    float val_buf[3] = {};
    int64_t idx_buf[3] = {-1, -1, -1};

    TensorView in(shape, DataType::f32, data);

    TopKAttributes attrs;
    attrs.type = TopKType::Min;
    attrs.axis = 0;
    attrs.k = 3;
    attrs.sorted = true;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = topk_desc(attrs, desc_arr);

    auto val_out = test::make_channel_first(descs[0], val_buf);
    auto idx_out = test::make_channel_first(descs[1], idx_buf);
    TensorView outs[] = {val_out, idx_out};
    const TensorView ins[] = {in};
    topk_run(attrs, outs, ins);

    // Sorted ascending: 1, 2, 3
    NNOPS_EXPECT_NEAR(val_buf[0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(val_buf[1], 2.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(val_buf[2], 3.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[0], 1);  // 1 at index 1
    NNOPS_EXPECT_EQ(idx_buf[1], 3);  // 2 at index 3
    NNOPS_EXPECT_EQ(idx_buf[2], 0);  // 3 at index 0
}

NNOPS_TEST(topk_1d_unsorted) {
    const int64_t shape[] = {5};
    float data[] = {10.0f, 3.0f, 8.0f, 1.0f, 6.0f};
    float val_buf[3] = {};
    int64_t idx_buf[3] = {-1, -1, -1};

    TensorView in(shape, DataType::f32, data);

    TopKAttributes attrs;
    attrs.type = TopKType::Max;
    attrs.axis = 0;
    attrs.k = 3;
    attrs.sorted = false;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = topk_desc(attrs, desc_arr);

    auto val_out = test::make_channel_first(descs[0], val_buf);
    auto idx_out = test::make_channel_first(descs[1], idx_buf);
    TensorView outs[] = {val_out, idx_out};
    const TensorView ins[] = {in};
    topk_run(attrs, outs, ins);

    // Unsorted: top 3 values are 10, 8, 6 (any order)
    float found_vals[3] = {val_buf[0], val_buf[1], val_buf[2]};
    int64_t found_idx[3] = {idx_buf[0], idx_buf[1], idx_buf[2]};

    bool has_10 = false, has_8 = false, has_6 = false;
    for (int i = 0; i < 3; ++i) {
        if (found_vals[i] == 10.0f) {
            has_10 = true;
        }
        if (found_vals[i] == 8.0f) {
            has_8 = true;
        }
        if (found_vals[i] == 6.0f) {
            has_6 = true;
        }
    }
    NNOPS_EXPECT_TRUE(has_10);
    NNOPS_EXPECT_TRUE(has_8);
    NNOPS_EXPECT_TRUE(has_6);

    for (int i = 0; i < 3; ++i) {
        NNOPS_EXPECT_NEAR(data[found_idx[i]], found_vals[i], 1e-6f);
    }
}

NNOPS_TEST(topk_2d_last_axis) {
    // [2, 4], k=2, axis=-1 (last axis): top-2 per row
    const int64_t shape[] = {2, 4};
    float data[] = {3.0f, 7.0f, 1.0f, 5.0f,
                    2.0f, 0.0f, 9.0f, 4.0f};
    float val_buf[4] = {};
    int64_t idx_buf[4] = {-1};

    TensorView in(shape, DataType::f32, data);

    TopKAttributes attrs;
    attrs.type = TopKType::Max;
    attrs.axis = -1;
    attrs.k = 2;
    attrs.sorted = true;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = topk_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 2);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 2);
    NNOPS_EXPECT_EQ(descs[0].dims[1], 2);

    auto val_out = test::make_channel_first(descs[0], val_buf);
    auto idx_out = test::make_channel_first(descs[1], idx_buf);
    TensorView outs[] = {val_out, idx_out};
    const TensorView ins[] = {in};
    topk_run(attrs, outs, ins);

    // Row 0: values [3, 7, 1, 5] → top-2: 7 at idx 1, 5 at idx 3
    NNOPS_EXPECT_NEAR(val_buf[0], 7.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[0], 1);
    NNOPS_EXPECT_NEAR(val_buf[1], 5.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[1], 3);

    // Row 1: values [2, 0, 9, 4] → top-2: 9 at idx 2, 4 at idx 3
    NNOPS_EXPECT_NEAR(val_buf[2], 9.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[2], 2);
    NNOPS_EXPECT_NEAR(val_buf[3], 4.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[3], 3);
}

NNOPS_TEST(topk_2d_axis0) {
    // [3, 2], k=2, axis=0: top-2 per column
    const int64_t shape[] = {3, 2};
    float data[] = {5.0f, 1.0f,
                    3.0f, 8.0f,
                    7.0f, 2.0f};
    float val_buf[4] = {};   // [2, 2]
    int64_t idx_buf[4] = {-1};

    TensorView in(shape, DataType::f32, data);

    TopKAttributes attrs;
    attrs.type = TopKType::Max;
    attrs.axis = 0;
    attrs.k = 2;
    attrs.sorted = true;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = topk_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 2);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 2);  // k=2
    NNOPS_EXPECT_EQ(descs[0].dims[1], 2);

    auto val_out = test::make_channel_first(descs[0], val_buf);
    auto idx_out = test::make_channel_first(descs[1], idx_buf);
    TensorView outs[] = {val_out, idx_out};
    const TensorView ins[] = {in};
    topk_run(attrs, outs, ins);

    // The output is a dense [k][inner] tensor, so it is read in row-major
    // order: rank j of every column first, then the next rank.
    // Col 0: values [5, 3, 7] → top-2: 7 at idx 2, 5 at idx 0
    // Col 1: values [1, 8, 2] → top-2: 8 at idx 1, 2 at idx 2
    NNOPS_EXPECT_NEAR(val_buf[0], 7.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[0], 2);
    NNOPS_EXPECT_NEAR(val_buf[1], 8.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[1], 1);
    NNOPS_EXPECT_NEAR(val_buf[2], 5.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[2], 0);
    NNOPS_EXPECT_NEAR(val_buf[3], 2.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[3], 2);
}

NNOPS_TEST(topk_k1_matches_argmax) {
    // k=1 should match ArgMax/ArgMin behavior
    const int64_t shape[] = {2, 5};
    float data[] = {3.0f, 8.0f, 1.0f, 5.0f, 2.0f,
                    7.0f, 0.0f, 9.0f, 4.0f, 6.0f};
    float val_buf[2] = {};
    int64_t idx_buf[2] = {-1, -1};

    TensorView in(shape, DataType::f32, data);

    TopKAttributes attrs;
    attrs.type = TopKType::Max;
    attrs.axis = -1;
    attrs.k = 1;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = topk_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 2);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 2);
    NNOPS_EXPECT_EQ(descs[0].dims[1], 1);

    auto val_out = test::make_channel_first(descs[0], val_buf);
    auto idx_out = test::make_channel_first(descs[1], idx_buf);
    TensorView outs[] = {val_out, idx_out};
    const TensorView ins[] = {in};
    topk_run(attrs, outs, ins);

    // Row 0: max is 8.0 at idx 1
    NNOPS_EXPECT_NEAR(val_buf[0], 8.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[0], 1);
    // Row 1: max is 9.0 at idx 2
    NNOPS_EXPECT_NEAR(val_buf[1], 9.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[1], 2);
}

NNOPS_TEST(topk_4d_channel_first) {
    // Channel-first [1, 2, 1, 4], k=2, axis=-1 (W axis)
    const int64_t shape[] = {1, 2, 1, 4};
    float data[] = {1.0f, 9.0f, 3.0f, 7.0f,   // C=0
                    4.0f, 2.0f, 8.0f, 6.0f};  // C=1
    float val_buf[4] = {};   // [1, 2, 1, 2]
    int64_t idx_buf[4] = {-1};

    TensorView in(shape, DataType::f32, data);

    TopKAttributes attrs;
    attrs.type = TopKType::Max;
    attrs.axis = -1;
    attrs.k = 2;
    attrs.sorted = true;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = topk_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 4);
    NNOPS_EXPECT_EQ(descs[0].dims[0], 1);
    NNOPS_EXPECT_EQ(descs[0].dims[1], 2);
    NNOPS_EXPECT_EQ(descs[0].dims[2], 1);
    NNOPS_EXPECT_EQ(descs[0].dims[3], 2);

    auto val_out = test::make_channel_first(descs[0], val_buf);
    auto idx_out = test::make_channel_first(descs[1], idx_buf);
    TensorView outs[] = {val_out, idx_out};
    const TensorView ins[] = {in};
    topk_run(attrs, outs, ins);

    // C=0: [1, 9, 3, 7] → top-2: 9 at idx 1, 7 at idx 3
    NNOPS_EXPECT_NEAR(val_buf[0], 9.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[0], 1);
    NNOPS_EXPECT_NEAR(val_buf[1], 7.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[1], 3);

    // C=1: [4, 2, 8, 6] → top-2: 8 at idx 2, 6 at idx 3
    NNOPS_EXPECT_NEAR(val_buf[2], 8.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[2], 2);
    NNOPS_EXPECT_NEAR(val_buf[3], 6.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[3], 3);
}

NNOPS_TEST(topk_5d_ncdhw) {
    // Channel-first 3D [1, 1, 2, 1, 3], k=2, axis=-1 (W axis)
    const int64_t shape[] = {1, 1, 2, 1, 3};
    float data[] = {10.0f, 2.0f, 6.0f,   // D=0
                    5.0f, 8.0f, 1.0f};  // D=1
    float val_buf[4] = {};   // [1, 1, 2, 1, 2]
    int64_t idx_buf[4] = {-1};

    TensorView in(shape, DataType::f32, data);

    TopKAttributes attrs;
    attrs.type = TopKType::Max;
    attrs.axis = -1;
    attrs.k = 2;
    attrs.sorted = true;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = topk_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].rank, 5);
    NNOPS_EXPECT_EQ(descs[0].dims[4], 2);  // W dim replaced by k

    auto val_out = test::make_channel_first(descs[0], val_buf);
    auto idx_out = test::make_channel_first(descs[1], idx_buf);
    TensorView outs[] = {val_out, idx_out};
    const TensorView ins[] = {in};
    topk_run(attrs, outs, ins);

    // D=0: [10, 2, 6] → top-2: 10 at idx 0, 6 at idx 2
    NNOPS_EXPECT_NEAR(val_buf[0], 10.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[0], 0);
    NNOPS_EXPECT_NEAR(val_buf[1], 6.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[1], 2);

    // D=1: [5, 8, 1] → top-2: 8 at idx 1, 5 at idx 0
    NNOPS_EXPECT_NEAR(val_buf[2], 8.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[2], 1);
    NNOPS_EXPECT_NEAR(val_buf[3], 5.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[3], 0);
}

// ============================================================
// Random tests
// ============================================================

NNOPS_TEST(topk_random_vs_ref) {
    auto [data, in] = test::make_random_tensor({5, 20}, -10.0f, 10.0f, 42);

    TopKAttributes attrs;
    attrs.type = TopKType::Max;
    attrs.axis = -1;
    attrs.k = 5;
    attrs.sorted = true;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = topk_desc(attrs, desc_arr);

    std::vector<float> val_buf(25);
    std::vector<int64_t> idx_buf(25);
    auto val_out = test::make_channel_first(descs[0], val_buf.data());
    auto idx_out = test::make_channel_first(descs[1], idx_buf.data());
    TensorView outs[] = {val_out, idx_out};
    const TensorView ins[] = {in};
    topk_run(attrs, outs, ins);

    // Verify each row's top-5 by brute force
    for (int64_t r = 0; r < 5; ++r) {
        struct Pair { float v; int64_t i; };
        std::vector<Pair> pairs(20);
        for (int64_t c = 0; c < 20; ++c) {
            pairs[static_cast<size_t>(c)] = {data[r * 20 + c], c};
        }
        std::sort(pairs.begin(), pairs.end(),
            [](const Pair& a, const Pair& b) { return a.v > b.v; });

        for (int64_t j = 0; j < 5; ++j) {
            int64_t offset = r * 5 + j;
            NNOPS_EXPECT_NEAR(val_buf[offset], pairs[j].v, 1e-4f);
            NNOPS_EXPECT_EQ(idx_buf[offset], pairs[j].i);
        }
    }
}

NNOPS_TEST(topk_random_min_vs_ref) {
    auto [data, in] = test::make_random_tensor({3, 15}, -10.0f, 10.0f, 77);

    TopKAttributes attrs;
    attrs.type = TopKType::Min;
    attrs.axis = -1;
    attrs.k = 4;
    attrs.sorted = true;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = topk_desc(attrs, desc_arr);

    std::vector<float> val_buf(12);
    std::vector<int64_t> idx_buf(12);
    auto val_out = test::make_channel_first(descs[0], val_buf.data());
    auto idx_out = test::make_channel_first(descs[1], idx_buf.data());
    TensorView outs[] = {val_out, idx_out};
    const TensorView ins[] = {in};
    topk_run(attrs, outs, ins);

    for (int64_t r = 0; r < 3; ++r) {
        struct Pair { float v; int64_t i; };
        std::vector<Pair> pairs(15);
        for (int64_t c = 0; c < 15; ++c) {
            pairs[static_cast<size_t>(c)] = {data[r * 15 + c], c};
        }
        std::sort(pairs.begin(), pairs.end(),
            [](const Pair& a, const Pair& b) { return a.v < b.v; });

        for (int64_t j = 0; j < 4; ++j) {
            int64_t offset = r * 4 + j;
            NNOPS_EXPECT_NEAR(val_buf[offset], pairs[j].v, 1e-4f);
            NNOPS_EXPECT_EQ(idx_buf[offset], pairs[j].i);
        }
    }
}

// ============================================================
// Edge cases
// ============================================================

NNOPS_TEST(topk_k_equals_axis_dim) {
    // k == axis_dim: should return all elements, sorted
    const int64_t shape[] = {4};
    float data[] = {3.0f, 1.0f, 4.0f, 2.0f};
    float val_buf[4] = {};
    int64_t idx_buf[4] = {-1};

    TensorView in(shape, DataType::f32, data);

    TopKAttributes attrs;
    attrs.type = TopKType::Max;
    attrs.axis = 0;
    attrs.k = 4;
    attrs.sorted = true;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = topk_desc(attrs, desc_arr);

    auto val_out = test::make_channel_first(descs[0], val_buf);
    auto idx_out = test::make_channel_first(descs[1], idx_buf);
    TensorView outs[] = {val_out, idx_out};
    const TensorView ins[] = {in};
    topk_run(attrs, outs, ins);

    // Sorted descending: 4 at 2, 3 at 0, 2 at 3, 1 at 1
    NNOPS_EXPECT_NEAR(val_buf[0], 4.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[0], 2);
    NNOPS_EXPECT_NEAR(val_buf[1], 3.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[1], 0);
    NNOPS_EXPECT_NEAR(val_buf[2], 2.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[2], 3);
    NNOPS_EXPECT_NEAR(val_buf[3], 1.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[3], 1);
}

NNOPS_TEST(topk_negative_axis) {
    // Negative axis: -3 means C axis in dense order (0=N, 1=C, 2=H, 3=W)
    const int64_t shape[] = {1, 3, 1, 2};  // Channel-first
    float data[] = {5.0f, 1.0f,   // C=0
                    2.0f, 4.0f,   // C=1
                    3.0f, 6.0f};  // C=2
    float val_buf[4] = {};   // [1, 2, 1, 2]
    int64_t idx_buf[4] = {-1};

    TensorView in(shape, DataType::f32, data);

    TopKAttributes attrs;
    attrs.type = TopKType::Max;
    attrs.axis = -3;  // C axis
    attrs.k = 2;
    attrs.sorted = true;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = topk_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].dims[1], 2);  // C dim replaced by k

    auto val_out = test::make_channel_first(descs[0], val_buf);
    auto idx_out = test::make_channel_first(descs[1], idx_buf);
    TensorView outs[] = {val_out, idx_out};
    const TensorView ins[] = {in};
    topk_run(attrs, outs, ins);

    // The output is dense [1][k][1][2], so the two ranks come one after the
    // other: (j=0, w=0), (j=0, w=1), (j=1, w=0), (j=1, w=1).
    // w=0: C values [5, 2, 3] → top-2: 5(idx 0), 3(idx 2)
    // w=1: C values [1, 4, 6] → top-2: 6(idx 2), 4(idx 1)
    NNOPS_EXPECT_NEAR(val_buf[0], 5.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[0], 0);
    NNOPS_EXPECT_NEAR(val_buf[1], 6.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[1], 2);
    NNOPS_EXPECT_NEAR(val_buf[2], 3.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[2], 2);
    NNOPS_EXPECT_NEAR(val_buf[3], 4.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[3], 1);
}

// ============================================================
// Two-output call: topk_desc answers both descriptors, topk_run runs it
// ============================================================

NNOPS_TEST(topk_class_api) {
    const int64_t shape[] = {5};
    float data[] = {2.0f, 8.0f, 4.0f, 1.0f, 6.0f};
    float val_buf[3] = {};
    int64_t idx_buf[3] = {-1};

    TensorView in(shape, DataType::f32, data);

    TopKAttributes attrs;
    attrs.type = TopKType::Max;
    attrs.axis = 0;
    attrs.k = 3;
    attrs.sorted = true;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = topk_desc(attrs, desc_arr);

    auto val_out = test::make_channel_first(descs[0], val_buf);
    auto idx_out = test::make_channel_first(descs[1], idx_buf);
    TensorView out_arr[] = {val_out, idx_out};

    const TensorView ins[] = {in};
    topk_run(attrs, out_arr, ins);

    NNOPS_EXPECT_NEAR(val_buf[0], 8.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[0], 1);
    NNOPS_EXPECT_NEAR(val_buf[1], 6.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[1], 4);
    NNOPS_EXPECT_NEAR(val_buf[2], 4.0f, 1e-6f);
    NNOPS_EXPECT_EQ(idx_buf[2], 2);
}

// ============================================================
// The axis-split route: fewer outer positions than workers
// ============================================================

/// A tiny thread pool: split [begin, end) over the calling thread plus three,
/// which is what makes the axis split (a single long row) reachable in a test.
static ComputeContext make_parallel_context(int nthreads) {
    ComputeContext ctx;
    auto slots = std::make_shared<int>(nthreads);
    ctx.cpu.num_threads = [slots]() { return *slots; };
    ctx.cpu.parallel_for = [slots](int64_t begin, int64_t end, const ParallelForBody& body) {
        const int nt = *slots;
        const int64_t n = end - begin;
        if (n <= 1 || nt <= 1) {
            for (int64_t i = begin; i < end; ++i) {
                body(i);
            }
            return;
        }
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nt - 1));
        const int64_t per = (n + nt - 1) / nt;
        for (int t = 1; t < nt; ++t) {
            const int64_t lo = begin + t * per;
            const int64_t hi = std::min(lo + per, end);
            if (lo >= hi) {
                break;
            }
            workers.emplace_back([&body, lo, hi] {
                for (int64_t i = lo; i < hi; ++i) {
                    body(i);
                }
            });
        }
        const int64_t hi0 = std::min(begin + per, end);
        for (int64_t i = begin; i < hi0; ++i) {
            body(i);
        }
        for (auto& w : workers) {
            w.join();
        }
    };
    return ctx;
}

NNOPS_TEST(topk_axis_split_matches_serial) {
    constexpr int64_t V = 20000;
    constexpr int64_t K = 7;
    std::vector<float> data(static_cast<size_t>(V));
    uint32_t seed = 12345u;
    for (int64_t i = 0; i < V; ++i) {
        seed = seed * 1664525u + 1013904223u;
        data[static_cast<size_t>(i)] =
            static_cast<float>(seed >> 8) * 1e-6f - 2.0f; // distinct values
    }

    const int64_t shape[] = {V};
    TensorView in(shape, DataType::f32, data.data());

    TopKAttributes attrs;
    attrs.type = TopKType::Max;
    attrs.axis = 0;
    attrs.k = K;
    attrs.sorted = true;

    auto d_in = in.desc();
    const TensorDesc desc_arr[] = {d_in};
    auto descs = topk_desc(attrs, desc_arr);

    std::vector<float> v_serial(static_cast<size_t>(K));
    std::vector<int64_t> i_serial(static_cast<size_t>(K));
    std::vector<float> v_par(static_cast<size_t>(K));
    std::vector<int64_t> i_par(static_cast<size_t>(K));

    {
        auto vo = test::make_channel_first(descs[0], v_serial.data());
        auto io = test::make_channel_first(descs[1], i_serial.data());
        TensorView outs[] = {vo, io};
        const TensorView ins[] = {in};
        topk_run(attrs, outs, ins);
    }
    {
        auto vo = test::make_channel_first(descs[0], v_par.data());
        auto io = test::make_channel_first(descs[1], i_par.data());
        TensorView outs[] = {vo, io};
        const TensorView ins[] = {in};
        topk_run(attrs, outs, ins, make_parallel_context(4));
    }

    for (int64_t j = 0; j < K; ++j) {
        NNOPS_EXPECT_NEAR(v_par[static_cast<size_t>(j)], v_serial[static_cast<size_t>(j)], 1e-6f);
        NNOPS_EXPECT_EQ(i_par[static_cast<size_t>(j)], i_serial[static_cast<size_t>(j)]);
    }

    // ... and the split answer is the brute-force one.
    std::vector<int64_t> order(static_cast<size_t>(V));
    for (int64_t i = 0; i < V; ++i) {
        order[static_cast<size_t>(i)] = i;
    }
    std::partial_sort(order.begin(), order.begin() + K, order.end(),
                      [&data](int64_t a, int64_t b) {
                          return data[static_cast<size_t>(a)] > data[static_cast<size_t>(b)];
                      });
    for (int64_t j = 0; j < K; ++j) {
        NNOPS_EXPECT_EQ(i_par[static_cast<size_t>(j)], order[static_cast<size_t>(j)]);
        NNOPS_EXPECT_NEAR(v_par[static_cast<size_t>(j)],
                          data[static_cast<size_t>(order[static_cast<size_t>(j)])], 1e-6f);
    }
}


#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_topk {

using namespace nnops;
using namespace nnops::test;

namespace {

struct TopKCase {
    std::vector<int64_t> shape;
    int64_t axis = -1;
    int64_t k = 1;
    TopKType type = TopKType::Max;
    bool sorted = true;
    DataType dtype = DataType::f32;
};

/// Exact multiples of 0.5 along the axis: every element in a row is distinct
/// even after f16 rounding, so both routes must return the same indices.
HostTensor make_distinct(const std::vector<int64_t>& shape, DataType dt,
                         int64_t axis)
{
    HostTensor t = make_host_zeroed(shape, dt, true);
    TensorView& v = t.view;
    const int64_t rank = v.rank();
    const int64_t count = v.numel();

    int64_t coords[TensorView::kMaxRank] = {};
    for (int64_t e = 0; e < count; ++e) {
        int64_t off = 0;
        for (int64_t d = 0; d < rank; ++d) { off += coords[d] * v.stride_elems(d); }
        const float val = static_cast<float>(coords[axis]) * 0.5f;
        if (dt == DataType::f16) {
            simd::s_store(&v.ptr<backend::cpu::half>()[off], val);
        } else {
            v.ptr<float>()[off] = val;
        }
        for (int64_t d = rank - 1; d >= 0; --d) {
            if (++coords[d] < v.shape(d)) { break; }
            coords[d] = 0;
        }
    }
    return t;
}

/// The logical elements in storage order, padding skipped.
std::vector<float> flatten(const HostTensor& t)
{
    const TensorView& v = t.view;
    const int64_t rows = v.rank() >= 2 ? v.total_rows() : 1;
    const int64_t cols = v.numel() / rows;
    std::vector<float> out;
    out.reserve(static_cast<size_t>(v.numel()));
    for (int64_t r = 0; r < rows; ++r) {
        const auto row = to_floats(t.bytes.data() + static_cast<size_t>(r * v.pitch()),
                                   v.data_type(), static_cast<size_t>(cols));
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

std::vector<int64_t> flatten_i64(const HostTensor& t)
{
    const TensorView& v = t.view;
    const int64_t rank = v.rank();
    std::vector<int64_t> out;
    out.reserve(static_cast<size_t>(v.numel()));

    int64_t coords[TensorView::kMaxRank] = {};
    for (int64_t e = 0; e < v.numel(); ++e) {
        int64_t off = 0;
        for (int64_t d = 0; d < rank; ++d) { off += coords[d] * v.stride_elems(d); }
        out.push_back(v.ptr<int64_t>()[off]);
        for (int64_t d = rank - 1; d >= 0; --d) {
            if (++coords[d] < v.shape(d)) { break; }
            coords[d] = 0;
        }
    }
    return out;
}

void run_case(const TopKCase& c, const char* what)
{
    TopKAttributes attrs;
    attrs.type = c.type;
    attrs.axis = c.axis;
    attrs.k = c.k;
    attrs.sorted = c.sorted;

    HostTensor in = c.dtype == DataType::f16
        ? make_distinct(c.shape, c.dtype, c.axis < 0
                                                ? c.axis + int64_t(c.shape.size())
                                                : c.axis)
        : make_host_random(c.shape, c.dtype, true, 29, -1.0f, 1.0f);

    const TensorDesc in_desc = in.view.desc();
    TensorDesc vd0, id0;
    NNOPS_EXPECT_TRUE(is_ok(topk_output_desc(attrs, {&in_desc, 1}, vd0, id0)));
    const std::vector<TensorDesc> descs = {vd0, id0};
    NNOPS_EXPECT_TRUE(descs.size() == 2);
    const TensorDesc vd = descs[0];
    const TensorDesc id = descs[1];
    NNOPS_EXPECT_TRUE(id.dtype == DataType::s64);

    // The outputs are dense — that is what their descriptors say (no row
    // stride); only the input carries the pitch a graph hands the op.
    HostTensor v_ref = make_host_zeroed(vd.dims, vd.dtype, false, vd.layout);
    HostTensor i_ref = make_host_zeroed(id.dims, id.dtype, false, id.layout);
    HostTensor v_dev = make_host_zeroed(vd.dims, vd.dtype, false, vd.layout);
    HostTensor i_dev = make_host_zeroed(id.dims, id.dtype, false, id.layout);

    const Status st = topk(attrs, v_ref.view, i_ref.view, in.view, cpu_context());
    NNOPS_EXPECT_TRUE(st == Status::ok);

    DeviceTensor din = to_device(in);
    DeviceTensor dv = alloc_like(v_dev.view, v_dev);
    DeviceTensor di = alloc_like(i_dev.view, i_dev);
    const Status ds = topk(attrs, dv.view, di.view, din.view, cuda_context());
    NNOPS_EXPECT_TRUE(ds == Status::ok);
    CudaBuffer::sync();
    from_device(dv, v_dev);
    from_device(di, i_dev);

    // The values come from the same comparisons on both sides, so they match to
    // the bit; the tolerance is only there to keep the message readable.
    const auto [tol_abs, tol_rel] = c.dtype == DataType::f16
        ? std::pair<float, float>{0.0f, 0.0f}
        : std::pair<float, float>{1e-6f, 1e-6f};

    if (c.sorted) {
        expect_same(v_dev, v_ref, tol_abs, tol_rel, what);
    } else {
        std::vector<float> g = flatten(v_dev);
        std::vector<float> w = flatten(v_ref);
        std::sort(g.begin(), g.end());
        std::sort(w.begin(), w.end());
        expect_close(g, w, tol_abs, tol_rel, what);
    }

    const std::vector<int64_t> gi = flatten_i64(i_dev);
    const std::vector<int64_t> wi = flatten_i64(i_ref);
    NNOPS_EXPECT_TRUE(gi.size() == wi.size());
    if (c.sorted) {
        NNOPS_EXPECT_TRUE(gi == wi);
    } else {
        std::vector<int64_t> gs = gi;
        std::vector<int64_t> ws = wi;
        std::sort(gs.begin(), gs.end());
        std::sort(ws.begin(), ws.end());
        NNOPS_EXPECT_TRUE(gs == ws);
    }
}

}  // namespace

NNOPS_TEST(cuda_topk_last_axis) {
    TopKCase c;
    c.shape = {2, 3, 16};
    c.k = 3;
    run_case(c, "cuda_topk_last_axis");
    c.k = 1;
    run_case(c, "cuda_topk_last_axis_k1");
    c.k = 16;                      // the whole axis
    c.type = TopKType::Min;
    run_case(c, "cuda_topk_last_axis_full_min");
}

NNOPS_TEST(cuda_topk_inner_axis) {
    TopKCase c;
    c.shape = {4, 6, 5};
    c.axis = 1;
    c.k = 2;
    run_case(c, "cuda_topk_inner_axis");
    c.type = TopKType::Min;
    run_case(c, "cuda_topk_inner_axis_min");
}

NNOPS_TEST(cuda_topk_outer_axis) {
    TopKCase c;
    c.shape = {5, 4, 3};
    c.axis = 0;
    c.k = 3;
    run_case(c, "cuda_topk_outer_axis");
    c.axis = -2;
    c.k = 1;
    run_case(c, "cuda_topk_outer_axis_wrapped");
}

NNOPS_TEST(cuda_topk_unsorted) {
    // The CUDA route always emits a sorted result, which `sorted = false`
    // permits, so both sides are compared as multisets.
    TopKCase c;
    c.shape = {3, 2, 24};
    c.k = 5;
    c.sorted = false;
    run_case(c, "cuda_topk_unsorted");
    c.type = TopKType::Min;
    run_case(c, "cuda_topk_unsorted_min");
}

NNOPS_TEST(cuda_topk_f16) {
    TopKCase c;
    c.shape = {2, 4, 32};
    c.dtype = DataType::f16;
    c.k = 4;
    run_case(c, "cuda_topk_f16");
    c.k = 8;
    c.type = TopKType::Min;
    c.shape = {3, 2, 8};
    run_case(c, "cuda_topk_f16_full_min");
}

NNOPS_TEST(cuda_topk_long_axis) {
    // More elements than one block covers, so a pass needs several rounds.
    TopKCase c;
    c.shape = {2, 1000};
    c.k = 7;
    run_case(c, "cuda_topk_long_axis");
    c.axis = 0;
    c.shape = {300, 2};
    c.k = 5;
    run_case(c, "cuda_topk_long_axis_outer");
}
}  // namespace cuda_merged_merged_topk
#endif  // NNOPS_HAS_CUDA
#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_general_test_topk_cpp {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::cg;



NNOPS_TEST(cuda_topk_selection) {
    for (int64_t k : {int64_t(1), int64_t(3), int64_t(5)}) {
        for (TopKType type : {TopKType::Max, TopKType::Min}) {
            HostTensor a = cg_distinct_by_axis({3, 9}, 1, DataType::f32);
            TopKAttributes attrs;
            attrs.k = k;
            attrs.axis = -1;
            attrs.type = type;
            // Values and the s64 indices must match exactly: the values are on a
            // grid the two backends share and distinct, so the order is fixed.
            cg_check(cg_topk_op(attrs), {&a}, 0.0, "topk");
        }
    }
    // A wide row with k above the register-list size, and one with many rows.
    HostTensor wide = cg_distinct_by_axis({2, 2048}, 1, DataType::f32);
    TopKAttributes attrs;
    attrs.k = 17;
    cg_check(cg_topk_op(attrs), {&wide}, 0.0, "topk wide");
}

}  // namespace cuda_merged_general_test_topk_cpp
#endif  // NNOPS_HAS_CUDA
