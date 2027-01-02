/// @file test_gather.cpp
/// @brief Gather family tests — one axis, per-element, and ND tuples.
///
/// Gather replaces the gathered axis with the index shape; GatherElements keeps
/// both ranks equal and swaps only the axis coordinate; GatherND reads a K-tuple
/// into the leading data axes. Indices are s64/s32 and may be negative (wrapping
/// from the end of the axis). The element copy is bit-exact for f16 and s64.
/// Out-of-range indices are rejected rather than read by default; on CUDA a
/// caller can turn the host check off (or run under graph capture), where the
/// kernel clamps the index instead.

#include "nnops/ops/gather.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "nnops/detail/simd/simd.hpp"

#include <vector>
#include "nnops/ops/scatter.hpp"
#include "common/cuda_test_helper.hpp"
#include <span>
#include <utility>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_move_helpers.hpp"
#include "nnops/nnops.hpp"
#include "nnops/ops/cast.hpp"   // not in the umbrella header
#include "nnops/ops/cumsum.hpp" // ditto
#include "nnops/ops/reduce.hpp"
#include "nnops/ops/softmax.hpp"
#include "nnops/ops/topk.hpp"
#include "nnops/ops/pool1d.hpp" // not in the umbrella header
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include "common/cuda_general_helpers.hpp"

using namespace nnops;

NNOPS_TEST(gather_axis0) {
    float data[] = {0, 1, 2, 3, 4, 5};
    const int64_t d_shape[] = {3, 2};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx[] = {1};
    const int64_t i_shape[] = {1};
    TensorView indices(i_shape, DataType::s64, idx);

    GatherAttributes attrs{0};
    const TensorDesc in_arr[] = {d.desc(), indices.desc()};
    TensorDesc desc0;
    gather_output_desc(attrs, in_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, 2);
    NNOPS_EXPECT_EQ(desc0.dims[0], 1);
    NNOPS_EXPECT_EQ(desc0.dims[1], 2);

    float out[2] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {d, indices};
    NNOPS_EXPECT_TRUE(gather(attrs, ov, ins[0], ins[1]) == Status::ok);
    NNOPS_EXPECT_NEAR(out[0], 2.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out[1], 3.0f, 1e-6f);
}

NNOPS_TEST(gather_axis1_2d_indices) {
    float data[] = {0, 1, 2, 3, 4, 5};
    const int64_t d_shape[] = {2, 3};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx[] = {2, 0, 1, 1};
    const int64_t i_shape[] = {2, 2};
    TensorView indices(i_shape, DataType::s64, idx);

    GatherAttributes attrs{1};
    const TensorDesc in_arr[] = {d.desc(), indices.desc()};
    TensorDesc desc0;
    gather_output_desc(attrs, in_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, 3);
    NNOPS_EXPECT_EQ(desc0.dims[0], 2);
    NNOPS_EXPECT_EQ(desc0.dims[1], 2);
    NNOPS_EXPECT_EQ(desc0.dims[2], 2);

    float out[8] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {d, indices};
    NNOPS_EXPECT_TRUE(gather(attrs, ov, ins[0], ins[1]) == Status::ok);

    // out[n, i, j] = data[n, idx[i, j]] — the index shape replaces the axis
    const float want[8] = {2, 0, 1, 1, 5, 3, 4, 4};
    for (int i = 0; i < 8; ++i) { NNOPS_EXPECT_NEAR(out[i], want[i], 1e-6f); }
}

NNOPS_TEST(gather_negative_and_s32) {
    float data[] = {10, 20, 30, 40};
    const int64_t d_shape[] = {4};
    TensorView d(d_shape, DataType::f32, data);

    int32_t idx[] = {-1, 0, -4};
    const int64_t i_shape[] = {3};
    TensorView indices(i_shape, DataType::s32, idx);

    GatherAttributes attrs{0};
    const TensorDesc in_arr[] = {d.desc(), indices.desc()};
    TensorDesc desc0;
    gather_output_desc(attrs, in_arr, desc0);

    float out[3] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {d, indices};
    NNOPS_EXPECT_TRUE(gather(attrs, ov, ins[0], ins[1]) == Status::ok);

    NNOPS_EXPECT_NEAR(out[0], 40.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out[1], 10.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out[2], 10.0f, 1e-6f);
}

NNOPS_TEST(gather_f16_exact) {
    using nnops::backend::cpu::half;
    using nnops::backend::cpu::half_to_bits;
    half data[4];
    const float vals[4] = {0.25f, -1.75f, 3.5f, 100.0f};
    for (int i = 0; i < 4; ++i) { simd::s_store(&data[i], vals[i]); }

    const int64_t d_shape[] = {4};
    TensorView d(d_shape, DataType::f16, data);

    int64_t idx[] = {3, 1};
    const int64_t i_shape[] = {2};
    TensorView indices(i_shape, DataType::s64, idx);

    GatherAttributes attrs{0};
    const TensorDesc in_arr[] = {d.desc(), indices.desc()};
    TensorDesc desc0;
    gather_output_desc(attrs, in_arr, desc0);

    half out[2];
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {d, indices};
    NNOPS_EXPECT_TRUE(gather(attrs, ov, ins[0], ins[1]) == Status::ok);

    NNOPS_EXPECT_EQ(half_to_bits(out[0]), half_to_bits(data[3]));
    NNOPS_EXPECT_EQ(half_to_bits(out[1]), half_to_bits(data[1]));
}

NNOPS_TEST(gather_rejects_out_of_range) {
    float data[] = {0, 1, 2};
    const int64_t d_shape[] = {3};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx[] = {3};  // one past the end
    const int64_t i_shape[] = {1};
    TensorView indices(i_shape, DataType::s64, idx);

    GatherAttributes attrs{0};
    const TensorDesc in_arr[] = {d.desc(), indices.desc()};
    TensorDesc desc0;
    gather_output_desc(attrs, in_arr, desc0);

    float out[1] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {d, indices};
    NNOPS_EXPECT_TRUE(gather(attrs, ov, ins[0], ins[1]) == Status::invalid_argument);
}

NNOPS_TEST(gather_elements_axis1) {
    float data[] = {1, 2, 3, 4, 5, 6};
    const int64_t d_shape[] = {2, 3};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx[] = {2, 0, 0, 1};
    const int64_t i_shape[] = {2, 2};
    TensorView indices(i_shape, DataType::s64, idx);

    GatherElementsAttributes attrs{1};
    const TensorDesc in_arr[] = {d.desc(), indices.desc()};
    TensorDesc desc0;
    gather_elements_output_desc(attrs, in_arr, desc0);
    NNOPS_EXPECT_EQ(desc0.dims[0], 2);
    NNOPS_EXPECT_EQ(desc0.dims[1], 2);

    float out[4] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {d, indices};
    NNOPS_EXPECT_TRUE(gather_elements(attrs, ov, ins[0], ins[1]) == Status::ok);

    const float want[4] = {3, 1, 4, 5};
    for (int i = 0; i < 4; ++i) { NNOPS_EXPECT_NEAR(out[i], want[i], 1e-6f); }
}

NNOPS_TEST(gather_elements_negative) {
    float data[] = {1, 2, 3, 4, 5, 6};
    const int64_t d_shape[] = {2, 3};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx[] = {-1, -2, -3, -1};
    const int64_t i_shape[] = {2, 2};
    TensorView indices(i_shape, DataType::s64, idx);

    GatherElementsAttributes attrs{1};
    const TensorDesc in_arr[] = {d.desc(), indices.desc()};
    TensorDesc desc0;
    gather_elements_output_desc(attrs, in_arr, desc0);

    float out[4] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {d, indices};
    NNOPS_EXPECT_TRUE(gather_elements(attrs, ov, ins[0], ins[1]) == Status::ok);

    // 2, 1 for row 0 and 0, 2 for row 1
    const float want[4] = {3, 2, 4, 6};
    for (int i = 0; i < 4; ++i) { NNOPS_EXPECT_NEAR(out[i], want[i], 1e-6f); }
}

NNOPS_TEST(gather_nd_basic) {
    float data[] = {0, 1, 2, 3, 4, 5, 6, 7};
    const int64_t d_shape[] = {2, 2, 2};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx[] = {0, 0, 1, 1};  // two tuples of K = 2
    const int64_t i_shape[] = {2, 2};
    TensorView indices(i_shape, DataType::s64, idx);

    GatherNDAttributes attrs{};
    const TensorDesc in_arr[] = {d.desc(), indices.desc()};
    TensorDesc desc0;
    gather_nd_output_desc(attrs, in_arr, desc0);
    NNOPS_EXPECT_EQ(desc0.rank, 2);
    NNOPS_EXPECT_EQ(desc0.dims[0], 2);
    NNOPS_EXPECT_EQ(desc0.dims[1], 2);

    float out[4] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {d, indices};
    NNOPS_EXPECT_TRUE(gather_nd(attrs, ov, ins[0], ins[1]) == Status::ok);

    const float want[4] = {0, 1, 6, 7};
    for (int i = 0; i < 4; ++i) { NNOPS_EXPECT_NEAR(out[i], want[i], 1e-6f); }
}

NNOPS_TEST(gather_nd_batch_dims) {
    float data[] = {0, 1, 2, 3, 4, 5, 6, 7};
    const int64_t d_shape[] = {2, 2, 2};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx[] = {0, 1};  // one tuple per batch entry, K = 1
    const int64_t i_shape[] = {2, 1};
    TensorView indices(i_shape, DataType::s64, idx);

    GatherNDAttributes attrs{1};
    const TensorDesc in_arr[] = {d.desc(), indices.desc()};
    TensorDesc desc0;
    gather_nd_output_desc(attrs, in_arr, desc0);
    NNOPS_EXPECT_EQ(desc0.rank, 2);
    NNOPS_EXPECT_EQ(desc0.dims[0], 2);
    NNOPS_EXPECT_EQ(desc0.dims[1], 2);

    float out[4] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {d, indices};
    NNOPS_EXPECT_TRUE(gather_nd(attrs, ov, ins[0], ins[1]) == Status::ok);

    // batch 0 tuple 0 → data[0][0]; batch 1 tuple 1 → data[1][1]
    const float want[4] = {0, 1, 6, 7};
    for (int i = 0; i < 4; ++i) { NNOPS_EXPECT_NEAR(out[i], want[i], 1e-6f); }
}

// ============================================================
// Rank-0 indices — a single scalar index, not an absent operand. The index
// shape replaces the gathered axis with nothing, so out.rank = data.rank - 1.
// ============================================================

NNOPS_TEST(gather_scalar_index_axis0) {
    float data[24];
    for (int i = 0; i < 24; ++i) { data[i] = static_cast<float>(i); }
    const int64_t d_shape[] = {3, 2, 1, 4};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx = 1;
    TensorView indices(std::span<const int64_t>(), DataType::s64, &idx);

    GatherAttributes attrs{0};
    TensorDesc desc0;
    NNOPS_EXPECT_TRUE(is_ok(gather_output_desc(attrs, d.desc(), indices.desc(), desc0)));
    NNOPS_EXPECT_EQ(desc0.rank, 3);
    NNOPS_EXPECT_EQ(desc0.dims[0], 2);
    NNOPS_EXPECT_EQ(desc0.dims[1], 1);
    NNOPS_EXPECT_EQ(desc0.dims[2], 4);
    NNOPS_EXPECT_TRUE(is_ok(gather_validate(attrs, d.desc(), indices.desc(), desc0)));

    float out[8] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    NNOPS_EXPECT_TRUE(is_ok(gather(attrs, ov, d, indices)));

    for (int i = 0; i < 8; ++i) { NNOPS_EXPECT_NEAR(out[i], data[8 + i], 1e-6f); }
}

NNOPS_TEST(gather_scalar_index_axis1) {
    float data[] = {0, 1, 2, 3, 4, 5};
    const int64_t d_shape[] = {1, 3, 2};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx = 1;
    TensorView indices(std::span<const int64_t>(), DataType::s64, &idx);

    GatherAttributes attrs{1};
    TensorDesc desc0;
    NNOPS_EXPECT_TRUE(is_ok(gather_output_desc(attrs, d.desc(), indices.desc(), desc0)));
    NNOPS_EXPECT_EQ(desc0.rank, 2);
    NNOPS_EXPECT_EQ(desc0.dims[0], 1);
    NNOPS_EXPECT_EQ(desc0.dims[1], 2);

    float out[2] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    NNOPS_EXPECT_TRUE(is_ok(gather(attrs, ov, d, indices)));
    NNOPS_EXPECT_NEAR(out[0], 2.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out[1], 3.0f, 1e-6f);
}

NNOPS_TEST(gather_scalar_index_negative) {
    float data[] = {10, 20, 30};
    const int64_t d_shape[] = {3};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx = -1;
    TensorView indices(std::span<const int64_t>(), DataType::s64, &idx);

    GatherAttributes attrs{0};
    TensorDesc desc0;
    NNOPS_EXPECT_TRUE(is_ok(gather_output_desc(attrs, d.desc(), indices.desc(), desc0)));
    NNOPS_EXPECT_EQ(desc0.rank, 0);

    float out = 0.0f;
    TensorView ov = test::make_channel_first(desc0, &out);
    NNOPS_EXPECT_TRUE(is_ok(gather(attrs, ov, d, indices)));
    NNOPS_EXPECT_NEAR(out, 30.0f, 1e-6f);
}

NNOPS_TEST(gather_scalar_index_rejects_out_of_range) {
    float data[] = {10, 20, 30};
    const int64_t d_shape[] = {3};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx = 3;  // one past the end
    TensorView indices(std::span<const int64_t>(), DataType::s64, &idx);

    GatherAttributes attrs{0};
    TensorDesc desc0;
    NNOPS_EXPECT_TRUE(is_ok(gather_output_desc(attrs, d.desc(), indices.desc(), desc0)));

    float out = 0.0f;
    TensorView ov = test::make_channel_first(desc0, &out);
    NNOPS_EXPECT_TRUE(gather(attrs, ov, d, indices) == Status::invalid_argument);
}

NNOPS_TEST(gather_elements_rejects_rank0_indices) {
    float data[] = {1, 2, 3, 4};
    const int64_t d_shape[] = {2, 2};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx = 0;
    TensorView indices(std::span<const int64_t>(), DataType::s64, &idx);

    GatherElementsAttributes attrs{0};
    TensorDesc desc0;
    NNOPS_EXPECT_TRUE(gather_elements_output_desc(attrs, d.desc(), indices.desc(), desc0) ==
                      Status::invalid_argument);
}

NNOPS_TEST(gather_nd_rejects_rank0_indices) {
    float data[] = {1, 2, 3, 4};
    const int64_t d_shape[] = {2, 2};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx = 0;
    TensorView indices(std::span<const int64_t>(), DataType::s64, &idx);

    GatherNDAttributes attrs{};
    TensorDesc desc0;
    NNOPS_EXPECT_TRUE(gather_nd_output_desc(attrs, d.desc(), indices.desc(), desc0) ==
                      Status::invalid_argument);
}

NNOPS_TEST(gather_nd_rejects_out_of_range) {
    float data[] = {0, 1, 2, 3};
    const int64_t d_shape[] = {2, 2};
    TensorView d(d_shape, DataType::f32, data);

    int64_t idx[] = {0, 2};  // column 2 does not exist
    const int64_t i_shape[] = {1, 2};
    TensorView indices(i_shape, DataType::s64, idx);

    GatherNDAttributes attrs{};
    const TensorDesc in_arr[] = {d.desc(), indices.desc()};
    TensorDesc desc0;
    gather_nd_output_desc(attrs, in_arr, desc0);

    float out[1] = {};
    TensorView ov = test::make_channel_first(desc0, out);
    const TensorView ins[] = {d, indices};
    NNOPS_EXPECT_TRUE(gather_nd(attrs, ov, ins[0], ins[1]) == Status::invalid_argument);
}
#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_gs_test_gather_cpp {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::mv;


// ============================================================
// Gather
// ============================================================

NNOPS_TEST(cuda_gather_axis0) {
    HostTensor d = mv_rnd({5, 3}, DataType::f32, true);
    HostTensor i = mv_idxs({2}, DataType::s64, {1, -1});   // -1 wraps to row 4
    const HostTensor in[] = {std::move(d), std::move(i)};
    run_op_both(free_op(GatherAttributes{0}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return gather_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return gather(a, o[0], i[0], i[1], c); }),
                std::span<const HostTensor>(in), "cuda_gather_axis0");
}


NNOPS_TEST(cuda_gather_axis1_2d_indices) {
    HostTensor d = mv_rnd({2, 3}, DataType::f32);
    HostTensor i = mv_idxs({2, 2}, DataType::s32, {2, 0, -1, 1});
    const HostTensor in[] = {std::move(d), std::move(i)};
    run_op_both(free_op(GatherAttributes{1}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return gather_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return gather(a, o[0], i[0], i[1], c); }),
                std::span<const HostTensor>(in), "cuda_gather_axis1");
}


NNOPS_TEST(cuda_gather_3d_mid_axis) {
    HostTensor d = mv_rnd({2, 4, 3}, DataType::f16);
    HostTensor i = mv_idxs({2, 2, 2}, DataType::s64, {0, 3, 2, 1, 3, 0, 1, 2});
    const HostTensor in[] = {std::move(d), std::move(i)};
    run_op_both(free_op(GatherAttributes{1}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return gather_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return gather(a, o[0], i[0], i[1], c); }),
                std::span<const HostTensor>(in), "cuda_gather_3d_mid");
}


NNOPS_TEST(cuda_gather_rank1_data) {
    // The gathered axis is the last one, so the whole output is elements rather
    // than rows of them.
    HostTensor d = mv_raw({6}, DataType::s32);
    HostTensor i = mv_idxs({4}, DataType::s32, {5, 0, 3, 2});
    const HostTensor in[] = {std::move(d), std::move(i)};
    run_op_both(free_op(GatherAttributes{0}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return gather_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return gather(a, o[0], i[0], i[1], c); }),
                std::span<const HostTensor>(in), "cuda_gather_rank1");
}


NNOPS_TEST(cuda_gather_int_data) {
    HostTensor d = mv_raw({3, 4}, DataType::s64);
    HostTensor i = mv_idxs({2, 2}, DataType::s64, {0, 2, 1, 0});
    const HostTensor in[] = {std::move(d), std::move(i)};
    run_op_both(free_op(GatherAttributes{1}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return gather_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return gather(a, o[0], i[0], i[1], c); }),
                std::span<const HostTensor>(in), "cuda_gather_s64");
}


// ============================================================
// GatherElements
// ============================================================

NNOPS_TEST(cuda_gather_elements_axis0) {
    HostTensor d = mv_rnd({3, 4}, DataType::f32);
    HostTensor i = mv_idxs({3, 4}, DataType::s64,
                        {0, 1, 2, 0, 2, 0, 1, 2, 1, 2, 0, -1});
    const HostTensor in[] = {std::move(d), std::move(i)};
    run_op_both(free_op(GatherElementsAttributes{0}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return gather_elements_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return gather_elements(a, o[0], i[0], i[1], c); }), std::span<const HostTensor>(in), "cuda_gather_elements_axis0");
}


NNOPS_TEST(cuda_gather_elements_axis1) {
    HostTensor d = mv_rnd({2, 3, 4}, DataType::f16);
    HostTensor i = mv_idxs({2, 3, 4}, DataType::s32,
                        {0, 1, 2, 3, 3, 2, 1, 0, -1, 0, 1, 2,
                         3, 0, 2, 1, 1, 1, 1, 1, 0, 3, 2, 1});
    const HostTensor in[] = {std::move(d), std::move(i)};
    run_op_both(free_op(GatherElementsAttributes{2}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return gather_elements_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return gather_elements(a, o[0], i[0], i[1], c); }), std::span<const HostTensor>(in), "cuda_gather_elements_axis2");
}


// ============================================================
// GatherND
// ============================================================

NNOPS_TEST(cuda_gather_nd_slice) {
    // K = 2 into a rank-3 tensor: each tuple picks a row, the output keeps the
    // trailing axis whole.
    HostTensor d = mv_rnd({2, 3, 4}, DataType::f32, true);
    HostTensor i = mv_idxs({2, 2}, DataType::s64, {0, 1, 1, -1});
    const HostTensor in[] = {std::move(d), std::move(i)};
    run_op_both(free_op(GatherNDAttributes{0}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return gather_nd_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return gather_nd(a, o[0], i[0], i[1], c); }), std::span<const HostTensor>(in), "cuda_gather_nd_slice");
}


NNOPS_TEST(cuda_gather_nd_scalar) {
    // K = the data rank: one element per tuple, so the output is the index shape
    // without its last axis.
    HostTensor d = mv_raw({3, 2, 4}, DataType::s8);
    HostTensor i = mv_idxs({2, 3}, DataType::s32, {2, 1, -1, 0, 0, 3});
    const HostTensor in[] = {std::move(d), std::move(i)};
    run_op_both(free_op(GatherNDAttributes{0}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return gather_nd_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return gather_nd(a, o[0], i[0], i[1], c); }), std::span<const HostTensor>(in), "cuda_gather_nd_scalar");
}


NNOPS_TEST(cuda_gather_nd_batch) {
    HostTensor d = mv_rnd({2, 3, 4}, DataType::f16);
    HostTensor i = mv_idxs({2, 1, 2}, DataType::s64, {2, 3, 0, 1});
    const HostTensor in[] = {std::move(d), std::move(i)};
    run_op_both(free_op(GatherNDAttributes{1}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return gather_nd_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return gather_nd(a, o[0], i[0], i[1], c); }), std::span<const HostTensor>(in), "cuda_gather_nd_batch");
}

}  // namespace cuda_merged_gs_test_gather_cpp
#endif  // NNOPS_HAS_CUDA

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_gs_test_gather_range {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::mv;

namespace {
template <class Op> Status run_op_cuda(Op&& op, std::initializer_list<const HostTensor*> ins)
{
    std::vector<TensorDesc> descs;
    for (const HostTensor* t : ins) {
        descs.push_back(t->view.desc());
    }
    const auto odescs = op.out_desc(descs, Backend::CUDA);
    if (odescs.empty()) {
        return Status::invalid_argument;
    }
    HostTensor out = make_host_zeroed(odescs[0].dims, odescs[0].dtype, false, odescs[0].layout);
    std::vector<DeviceTensor> dins;
    std::vector<TensorView> dviews;
    for (const HostTensor* t : ins) {
        dins.push_back(to_device(*t));
        dviews.push_back(dins.back().view);
    }
    DeviceTensor dout = alloc_like(out.view, out);
    TensorView ov = dout.view;
    return op.compute(Backend::CUDA, std::span<TensorView>(&ov, 1),
                      std::span<const TensorView>(dviews.data(), dviews.size()));
}
}  // namespace

NNOPS_TEST(cuda_gather_rejects_out_of_range) {
    HostTensor d = mv_rnd({3}, DataType::f32);
    HostTensor i = mv_idxs({1}, DataType::s64, {3});
    const HostTensor ins[] = {d, i};
    auto op = free_op(GatherAttributes{0},
                      [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return gather_output_desc(at, d, o); },
                      [](auto& a, auto o, auto i, auto& c) { return gather(a, o[0], i[0], i[1], c); });
    NNOPS_EXPECT_EQ(run_op_cuda(op, {&ins[0], &ins[1]}), Status::invalid_argument);

    HostTensor d2 = mv_rnd({2, 3}, DataType::f32);
    HostTensor i2 = mv_idxs({2, 1}, DataType::s32, {3, 1});
    const HostTensor ins2[] = {d2, i2};
    auto eop = free_op(GatherElementsAttributes{1},
                       [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return gather_elements_output_desc(at, d, o); },
                       [](auto& a, auto o, auto i, auto& c) { return gather_elements(a, o[0], i[0], i[1], c); });
    NNOPS_EXPECT_EQ(run_op_cuda(eop, {&ins2[0], &ins2[1]}), Status::invalid_argument);

    HostTensor dnd = mv_rnd({3, 2, 4}, DataType::f32);
    HostTensor ind = mv_idxs({1, 2}, DataType::s64, {3, 1});
    const HostTensor insnd[] = {dnd, ind};
    auto nop = free_op(GatherNDAttributes{0},
                       [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return gather_nd_output_desc(at, d, o); },
                       [](auto& a, auto o, auto i, auto& c) { return gather_nd(a, o[0], i[0], i[1], c); });
    NNOPS_EXPECT_EQ(run_op_cuda(nop, {&insnd[0], &insnd[1]}), Status::invalid_argument);
}

NNOPS_TEST(cuda_gather_validation_opt_out_clamps) {
    // Turning the host round trip off keeps the call asynchronous and takes the
    // kernel's bounds-safe clamp: index 3 into 3 rows reads row 2.
    HostTensor d = mv_rnd({3}, DataType::f32);
    HostTensor i = mv_idxs({1}, DataType::s64, {3});
    const std::vector<int64_t> oshape{1};
    HostTensor out = make_host_zeroed(oshape, DataType::f32, false);
    DeviceTensor dd = to_device(d);
    DeviceTensor di = to_device(i);
    DeviceTensor dout = alloc_like(out.view, out);
    ComputeContext ctx;
    ctx.backend = Backend::CUDA;
    ctx.cuda_validate_indices = false;
    TensorView ov = dout.view;
    NNOPS_EXPECT_EQ(gather(GatherAttributes{0}, ov, dd.view, di.view, ctx), Status::ok);
    CudaBuffer::sync();
    from_device(dout, out);
    const float* dp = reinterpret_cast<const float*>(d.bytes.data());
    const float* op = reinterpret_cast<const float*>(out.bytes.data());
    NNOPS_EXPECT_NEAR(op[0], dp[2], 1e-6f);
}

NNOPS_TEST(cuda_gather_capture_clamps_without_host_sync) {
    // A captured stream must not see the validating pre-pass's synchronize:
    // the gather is captured directly and clamps an out-of-range index.
    HostTensor d = mv_rnd({3}, DataType::f32);
    HostTensor i = mv_idxs({1}, DataType::s64, {3});
    const std::vector<int64_t> oshape{1};
    HostTensor out = make_host_zeroed(oshape, DataType::f32, false);
    DeviceTensor dd = to_device(d);
    DeviceTensor di = to_device(i);
    DeviceTensor dout = alloc_like(out.view, out);
    CudaBuffer::sync();
    cudaStream_t cap = nullptr;
    NNOPS_CUDA_CHECK(cudaStreamCreate(&cap));
    NNOPS_CUDA_CHECK(cudaStreamBeginCapture(cap, cudaStreamCaptureModeGlobal));
    ComputeContext ctx;
    ctx.backend = Backend::CUDA;
    ctx.cuda_stream = cap;
    TensorView ov = dout.view;
    const Status st = gather(GatherAttributes{0}, ov, dd.view, di.view, ctx);
    cudaGraph_t graph = nullptr;
    const cudaError_t end_err = cudaStreamEndCapture(cap, &graph);
    NNOPS_EXPECT_EQ(st, Status::ok);
    NNOPS_EXPECT_EQ(end_err, cudaSuccess);
    if (end_err == cudaSuccess && graph != nullptr) {
        cudaGraphExec_t exec = nullptr;
        NNOPS_CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
        NNOPS_CUDA_CHECK(cudaGraphLaunch(exec, cap));
        CudaBuffer::sync();
        NNOPS_CUDA_CHECK(cudaGraphExecDestroy(exec));
    }
    if (graph != nullptr) {
        NNOPS_CUDA_CHECK(cudaGraphDestroy(graph));
    }
    NNOPS_CUDA_CHECK(cudaStreamDestroy(cap));
    from_device(dout, out);
    const float* dp = reinterpret_cast<const float*>(d.bytes.data());
    const float* op = reinterpret_cast<const float*>(out.bytes.data());
    NNOPS_EXPECT_NEAR(op[0], dp[2], 1e-6f);
}

}  // namespace cuda_merged_gs_test_gather_range
#endif
