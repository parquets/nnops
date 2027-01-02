/// @file test_concat.cpp
/// @brief Unit tests for Concat (CPU and CUDA) on dense and NHWC tensors.
///
/// The NHWC cases are a convert → concat → convert-back roundtrip compared
/// against concat_ref on the dense inputs; the C-axis ones exercise the
/// interleaved-channel axis merge.

#include "nnops/ops/concat.hpp"
#include "common/test_harness.hpp"
#include "common/random_tensor.hpp"
#include "common/compare.hpp"
#include "common/test_helpers.hpp"
#include "common/channel_last.hpp"

#include <vector>
#include <cstring>
#include <span>
#include "nnops/ops/pad.hpp"
#include "nnops/ops/permute.hpp"
#include "nnops/ops/slice.hpp"
#include "nnops/ops/split.hpp"
#include "nnops/ops/tile.hpp"
#include "common/cuda_test_helper.hpp"
#include <utility>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_move_helpers.hpp"

using namespace nnops;

// Reference kernel, declared test-locally (not exported through a header).
namespace nnops::backend::cpu::reference {
    void concat_ref(const ConcatAttributes& attrs,
                    TensorView& output,
                    std::span<const TensorView> inputs,
                    const ComputeContext& ctx);
}

namespace {

/// Convert → concat → convert-back, compared against the dense-order reference.
void test_concat_nhwc(const std::vector<std::vector<int64_t>>& in_shapes,
                               int64_t axis,
                               DataType dtype = DataType::f32)
{
    const int64_t N = static_cast<int64_t>(in_shapes.size());
    NNOPS_ASSERT(N >= 2);

    const int64_t rank = static_cast<int64_t>(in_shapes[0].size());
    const int64_t srank = rank - 2;
    const TensorLayout channel_first_layout = TensorLayout::Dense;
    const TensorLayout cl_layout = (srank == 3) ? TensorLayout::NDHWC : TensorLayout::NHWC;

    std::vector<std::vector<float>> in_bufs(N);
    std::vector<TensorView> in_channel_firsts(N);
    for (int64_t i = 0; i < N; ++i) {
        auto [buf, tv] = test::make_random_tensor(in_shapes[static_cast<size_t>(i)], -1.0f, 1.0f,
                                                   42 + static_cast<int>(i));
        in_bufs[static_cast<size_t>(i)] = std::move(buf);
        in_channel_firsts[static_cast<size_t>(i)] = tv;
    }

    // Golden: concat_ref on the dense-order inputs.
    ConcatAttributes attrs;
    attrs.axis = axis;

    std::vector<TensorDesc> channel_first_descs(N);
    for (int64_t i = 0; i < N; ++i) {
        channel_first_descs[static_cast<size_t>(i)] = in_channel_firsts[static_cast<size_t>(i)].desc();
    }
    TensorDesc ref_desc;
    concat_output_desc(attrs, channel_first_descs, ref_desc);

    std::vector<float> ref_out(static_cast<size_t>(ref_desc.numel()));
    TensorView out_ref = test::make_channel_first(ref_desc, ref_out.data());

    std::vector<TensorView> ref_ins(N);
    for (int64_t i = 0; i < N; ++i) {
        ref_ins[static_cast<size_t>(i)] = in_channel_firsts[static_cast<size_t>(i)];
    }

    {
        ComputeContext ctx;
        backend::cpu::reference::concat_ref(attrs, out_ref, ref_ins, ctx);
    }

    // Channel-last path: convert each input, concat, convert back. The dense
    // dims [N, C, spatial...] become [N, spatial..., C] and the concat axis
    // moves with them.
    const auto to_cl_axis = [&](int64_t a) {
        const int64_t ax = a < 0 ? a + rank : a;
        if (ax == 0) { return int64_t(0); }
        if (ax == 1) { return rank - 1; }
        return ax - 1;
    };
    std::vector<std::vector<float>> cl_bufs(N);
    std::vector<TensorView> in_cls(N);
    for (int64_t i = 0; i < N; ++i) {
        const TensorView& cf = in_channel_firsts[static_cast<size_t>(i)];
        const int64_t in_N = cf.shape(0);
        const int64_t in_C = cf.shape(1);
        const int64_t in_S = cf.numel() / (in_N * in_C);
        cl_bufs[static_cast<size_t>(i)] = test::to_channel_last(
            std::span<const float>(cf.ptr<float>(), static_cast<size_t>(cf.numel())),
            in_N, in_C, in_S);
        int64_t cl_shape[8] = {};
        cl_shape[0] = in_N;
        for (int64_t d = 2; d < rank; ++d) { cl_shape[d - 1] = cf.shape(d); }
        cl_shape[rank - 1] = in_C;
        in_cls[static_cast<size_t>(i)] = TensorView(
            std::span<const int64_t>(cl_shape, static_cast<size_t>(rank)), DataType::f32,
            cl_bufs[static_cast<size_t>(i)].data(), cl_layout);
    }

    ConcatAttributes cl_attrs = attrs;
    cl_attrs.axis = to_cl_axis(axis);
    std::vector<TensorDesc> cl_descs_in(N);
    for (int64_t i = 0; i < N; ++i) {
        cl_descs_in[static_cast<size_t>(i)] = in_cls[static_cast<size_t>(i)].desc();
    }
    TensorDesc concat_desc;
    concat_output_desc(cl_attrs, cl_descs_in, concat_desc);

    NNOPS_EXPECT_EQ(concat_desc.rank, rank);
    NNOPS_EXPECT_EQ(concat_desc.layout, cl_layout);
    NNOPS_EXPECT_EQ(concat_desc.dtype, dtype);

    std::vector<float> concat_buf(static_cast<size_t>(concat_desc.numel()));
    TensorView out_cl(std::span<const int64_t>(concat_desc.dims.data(),
                                              static_cast<size_t>(concat_desc.rank)),
                      DataType::f32, concat_buf.data(), cl_layout);

    std::vector<TensorView> concat_ins(N);
    for (int64_t i = 0; i < N; ++i) {
        concat_ins[static_cast<size_t>(i)] = in_cls[static_cast<size_t>(i)];
    }
    concat(cl_attrs, out_cl, concat_ins);

    const int64_t out_N = out_cl.shape(0);
    const int64_t out_C = out_cl.shape(rank - 1);
    const int64_t out_S = out_cl.numel() / (out_N * out_C);
    std::vector<float> res_channel_first = test::to_channel_first(
        std::span<const float>(out_cl.ptr<float>(), static_cast<size_t>(out_cl.numel())),
        out_N, out_C, out_S);
    TensorView res_view(out_cl.shape_span(), DataType::f32, res_channel_first.data(),
                        channel_first_layout);

    NNOPS_EXPECT_TRUE(test::allclose(res_view, out_ref, 1e-5f, 1e-5f));
}

}  // anonymous namespace

// ============================================================
// Hand-verified tests
// ============================================================

NNOPS_TEST(concat_1d_basic) {
    const int64_t shape[] = {3};
    float a_data[] = {1.0f, 2.0f, 3.0f};
    float b_data[] = {4.0f, 5.0f, 6.0f};
    float out_data[6] = {};

    TensorView a(shape, DataType::f32, a_data);
    TensorView b(shape, DataType::f32, b_data);

    ConcatAttributes attrs;
    attrs.axis = 0;

    auto d_a = a.desc();
    auto d_b = b.desc();
    const TensorDesc desc_arr[] = {d_a, d_b};
    TensorDesc desc0;
    concat_output_desc(attrs, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, 1);
    NNOPS_EXPECT_EQ(desc0.dims[0], 6);

    auto output = test::make_channel_first(desc0, out_data);
    const TensorView ins[] = {a, b};
    concat(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_data[0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[1], 2.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[2], 3.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[3], 4.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[4], 5.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[5], 6.0f, 1e-6f);
}

NNOPS_TEST(concat_2d_axis0) {
    // Concat along batch dim: [2,3] + [1,3] → [3,3]
    const int64_t shape_a[] = {2, 3};
    const int64_t shape_b[] = {1, 3};
    float a_data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    float b_data[] = {7.0f, 8.0f, 9.0f};
    float out_data[9] = {};

    TensorView a(shape_a, DataType::f32, a_data);
    TensorView b(shape_b, DataType::f32, b_data);

    ConcatAttributes attrs;
    attrs.axis = 0;

    auto d_a = a.desc();
    auto d_b = b.desc();
    const TensorDesc desc_arr[] = {d_a, d_b};
    TensorDesc desc0;
    concat_output_desc(attrs, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, 2);
    NNOPS_EXPECT_EQ(desc0.dims[0], 3);
    NNOPS_EXPECT_EQ(desc0.dims[1], 3);

    auto output = test::make_channel_first(desc0, out_data);
    const TensorView ins[] = {a, b};
    concat(attrs, output, ins);

    // Row 0: from a
    NNOPS_EXPECT_NEAR(out_data[0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[1], 2.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[2], 3.0f, 1e-6f);
    // Row 1: from a
    NNOPS_EXPECT_NEAR(out_data[3], 4.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[4], 5.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[5], 6.0f, 1e-6f);
    // Row 2: from b
    NNOPS_EXPECT_NEAR(out_data[6], 7.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[7], 8.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[8], 9.0f, 1e-6f);
}

NNOPS_TEST(concat_2d_axis1) {
    // Concat along column dim: [2,3] + [2,2] → [2,5]
    const int64_t shape_a[] = {2, 3};
    const int64_t shape_b[] = {2, 2};
    float a_data[] = {1.0f, 2.0f, 3.0f,
                      4.0f, 5.0f, 6.0f};
    float b_data[] = {7.0f, 8.0f,
                      9.0f, 10.0f};
    float out_data[10] = {};

    TensorView a(shape_a, DataType::f32, a_data);
    TensorView b(shape_b, DataType::f32, b_data);

    ConcatAttributes attrs;
    attrs.axis = 1;

    auto d_a = a.desc();
    auto d_b = b.desc();
    const TensorDesc desc_arr[] = {d_a, d_b};
    TensorDesc desc0;
    concat_output_desc(attrs, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, 2);
    NNOPS_EXPECT_EQ(desc0.dims[0], 2);
    NNOPS_EXPECT_EQ(desc0.dims[1], 5);

    auto output = test::make_channel_first(desc0, out_data);
    const TensorView ins[] = {a, b};
    concat(attrs, output, ins);

    // Row 0: 1,2,3,7,8
    NNOPS_EXPECT_NEAR(out_data[0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[1], 2.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[2], 3.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[3], 7.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[4], 8.0f, 1e-6f);
    // Row 1: 4,5,6,9,10
    NNOPS_EXPECT_NEAR(out_data[5], 4.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[6], 5.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[7], 6.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[8], 9.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[9], 10.0f, 1e-6f);
}

NNOPS_TEST(concat_3d_axis1) {
    // Concat along channel dim: [1,2,3] + [1,3,3] → [1,5,3]
    const int64_t shape_a[] = {1, 2, 3};
    const int64_t shape_b[] = {1, 3, 3};
    // A: [a0,a1,a2, a3,a4,a5]
    // B: [b0,b1,b2, b3,b4,b5, b6,b7,b8]
    float a_data[] = {1.0f, 2.0f, 3.0f,
                      4.0f, 5.0f, 6.0f};
    float b_data[] = {7.0f, 8.0f, 9.0f,
                      10.0f, 11.0f, 12.0f,
                      13.0f, 14.0f, 15.0f};
    float out_data[15] = {};

    TensorView a(shape_a, DataType::f32, a_data);
    TensorView b(shape_b, DataType::f32, b_data);

    ConcatAttributes attrs;
    attrs.axis = 1;

    auto d_a = a.desc();
    auto d_b = b.desc();
    const TensorDesc desc_arr[] = {d_a, d_b};
    TensorDesc desc0;
    concat_output_desc(attrs, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, 3);
    NNOPS_EXPECT_EQ(desc0.dims[0], 1);
    NNOPS_EXPECT_EQ(desc0.dims[1], 5);
    NNOPS_EXPECT_EQ(desc0.dims[2], 3);

    auto output = test::make_channel_first(desc0, out_data);
    const TensorView ins[] = {a, b};
    concat(attrs, output, ins);

    // Channel 0 (from A): 1,2,3
    NNOPS_EXPECT_NEAR(out_data[0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[1], 2.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[2], 3.0f, 1e-6f);
    // Channel 1 (from A): 4,5,6
    NNOPS_EXPECT_NEAR(out_data[3], 4.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[4], 5.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[5], 6.0f, 1e-6f);
    // Channel 2 (from B): 7,8,9
    NNOPS_EXPECT_NEAR(out_data[6], 7.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[7], 8.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[8], 9.0f, 1e-6f);
    // Channel 3 (from B): 10,11,12
    NNOPS_EXPECT_NEAR(out_data[9], 10.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[10], 11.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[11], 12.0f, 1e-6f);
    // Channel 4 (from B): 13,14,15
    NNOPS_EXPECT_NEAR(out_data[12], 13.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[13], 14.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[14], 15.0f, 1e-6f);
}

NNOPS_TEST(concat_three_inputs) {
    // Three inputs: [2] + [3] + [2] → [7]
    float a_data[] = {1.0f, 2.0f};
    float b_data[] = {3.0f, 4.0f, 5.0f};
    float c_data[] = {6.0f, 7.0f};
    float out_data[7] = {};

    const int64_t shape_a[] = {2};
    const int64_t shape_b[] = {3};
    const int64_t shape_c[] = {2};

    TensorView a(shape_a, DataType::f32, a_data);
    TensorView b(shape_b, DataType::f32, b_data);
    TensorView c(shape_c, DataType::f32, c_data);

    ConcatAttributes attrs;
    attrs.axis = 0;

    auto d_a = a.desc();
    auto d_b = b.desc();
    auto d_c = c.desc();
    const TensorDesc desc_arr[] = {d_a, d_b, d_c};
    TensorDesc desc0;
    concat_output_desc(attrs, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.dims[0], 7);

    auto output = test::make_channel_first(desc0, out_data);
    const TensorView ins[] = {a, b, c};
    concat(attrs, output, ins);

    NNOPS_EXPECT_NEAR(out_data[0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[1], 2.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[2], 3.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[3], 4.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[4], 5.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[5], 6.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[6], 7.0f, 1e-6f);
}

NNOPS_TEST(concat_negative_axis) {
    // axis=-1 means last axis (same as axis=1 for 2D)
    const int64_t shape[] = {2, 3};
    float a_data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    float b_data[] = {7.0f, 8.0f, 9.0f, 10.0f};
    float out_data[10] = {};

    const int64_t shape_b[] = {2, 2};
    TensorView a(shape, DataType::f32, a_data);
    TensorView b(shape_b, DataType::f32, b_data);

    ConcatAttributes attrs;
    attrs.axis = -1;

    auto d_a = a.desc();
    auto d_b = b.desc();
    const TensorDesc desc_arr[] = {d_a, d_b};
    TensorDesc desc0;
    concat_output_desc(attrs, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.dims[0], 2);
    NNOPS_EXPECT_EQ(desc0.dims[1], 5);

    auto output = test::make_channel_first(desc0, out_data);
    const TensorView ins[] = {a, b};
    concat(attrs, output, ins);

    // Row 0: 1,2,3,7,8
    NNOPS_EXPECT_NEAR(out_data[0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[1], 2.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[2], 3.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[3], 7.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[4], 8.0f, 1e-6f);
}

NNOPS_TEST(concat_channel_first_axis1) {
    // Channel-first [1,2,2,2] + [1,3,2,2] → [1,5,2,2]
    const int64_t shape_a[] = {1, 2, 2, 2};
    const int64_t shape_b[] = {1, 3, 2, 2};

    // A: 8 elements = 2 channels × 4 spatial each
    float a_data[] = {1.0f, 2.0f, 3.0f, 4.0f,     // ch0
                      5.0f, 6.0f, 7.0f, 8.0f};    // ch1
    // B: 12 elements = 3 channels × 4 spatial each
    float b_data[] = {9.0f, 10.0f, 11.0f, 12.0f,   // ch2
                      13.0f, 14.0f, 15.0f, 16.0f,  // ch3
                      17.0f, 18.0f, 19.0f, 20.0f}; // ch4
    float out_data[20] = {};

    TensorView a(shape_a, DataType::f32, a_data);
    TensorView b(shape_b, DataType::f32, b_data);

    ConcatAttributes attrs;
    attrs.axis = 1;

    auto d_a = a.desc();
    auto d_b = b.desc();
    const TensorDesc desc_arr[] = {d_a, d_b};
    TensorDesc desc0;
    concat_output_desc(attrs, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, 4);
    NNOPS_EXPECT_EQ(desc0.dims[1], 5);

    auto output = test::make_channel_first(desc0, out_data);
    const TensorView ins[] = {a, b};
    concat(attrs, output, ins);

    // Check channel 0 (1,2,3,4)
    NNOPS_EXPECT_NEAR(out_data[0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[3], 4.0f, 1e-6f);
    // Check channel 1 (5,6,7,8)
    NNOPS_EXPECT_NEAR(out_data[4], 5.0f, 1e-6f);
    // Check channel 4 (17,18,19,20)
    NNOPS_EXPECT_NEAR(out_data[16], 17.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[19], 20.0f, 1e-6f);
}

NNOPS_TEST(concat_random_2d_ref_vs_simd) {
    // One op instance, two output buffers: the two runs must agree.
    const int64_t shape_a[] = {4, 7};
    const int64_t shape_b[] = {4, 5};

    auto [a_data, a] = test::make_random_tensor({4, 7}, -1.0f, 1.0f, 42);
    auto [b_data, b] = test::make_random_tensor({4, 5}, -1.0f, 1.0f, 99);

    const int64_t total_out = 4 * 12;
    std::vector<float> out_simd(total_out, 0.0f);
    std::vector<float> out_ref(total_out, 0.0f);

    ConcatAttributes attrs;
    attrs.axis = 1;

    auto d_a = a.desc();
    auto d_b = b.desc();
    const TensorDesc desc_arr[] = {d_a, d_b};
    TensorDesc desc0;
    concat_output_desc(attrs, desc_arr, desc0);

    auto output1 = test::make_channel_first(desc0, out_simd.data());
    const TensorView ins[] = {a, b};
    concat(attrs, output1, ins);

    auto output2 = test::make_channel_first(desc0, out_ref.data());
    concat(attrs, output2, ins);

    for (int64_t i = 0; i < total_out; ++i) {
        NNOPS_EXPECT_NEAR(out_simd[i], out_ref[i], 1e-6f);
    }
}

// ============================================================
// Layout tests
// ============================================================

NNOPS_TEST(concat_nhwc_axis0) {
    // Concat on N axis, NHWC: [2, 3, 4, 4] + [1, 3, 4, 4] -> [3, 3, 4, 4]
    test_concat_nhwc({{2, 3, 4, 4}, {1, 3, 4, 4}}, 0);
}

NNOPS_TEST(concat_nhwc_axis1_c3_c5) {
    // Concat on C axis: 3ch + 5ch → 8ch (single channel block)
    test_concat_nhwc({{1, 3, 4, 4}, {1, 5, 4, 4}}, 1);
}

NNOPS_TEST(concat_nhwc_axis1_c7_c5) {
    // C axis: 7ch + 5ch → 12ch 
    test_concat_nhwc({{1, 7, 4, 4}, {1, 5, 4, 4}}, 1);
}

NNOPS_TEST(concat_nhwc_axis1_c10_c6) {
    // C axis: 10ch + 6ch → 16ch 
    test_concat_nhwc({{1, 10, 4, 4}, {1, 6, 4, 4}}, 1);
}

NNOPS_TEST(concat_nhwc_axis1_c2_c3_c3) {
    // Three inputs on C axis: 2ch + 3ch + 3ch → 8ch
    test_concat_nhwc({{1, 2, 4, 4}, {1, 3, 4, 4}, {1, 3, 4, 4}}, 1);
}

NNOPS_TEST(concat_nhwc_axis1_c1_c1) {
    // Small C: 1 + 1 → 2 
    test_concat_nhwc({{1, 1, 8, 8}, {1, 1, 8, 8}}, 1);
}

NNOPS_TEST(concat_nhwc_axis1_multibatch) {
    // Multi-batch C-axis concat: N=2
    test_concat_nhwc({{2, 5, 4, 4}, {2, 3, 4, 4}}, 1);
}

NNOPS_TEST(concat_nhwc_axis2_H) {
    // Concat on H axis, NHWC: [1, 3, 4, 4] + [1, 3, 6, 4] -> [1, 3, 10, 4]
    test_concat_nhwc({{1, 3, 4, 4}, {1, 3, 6, 4}}, 2);
}

NNOPS_TEST(concat_nhwc_axis3_W) {
    // Concat on W axis, NHWC: [1, 3, 4, 6] + [1, 3, 4, 4] -> [1, 3, 4, 10]
    test_concat_nhwc({{1, 3, 4, 6}, {1, 3, 4, 4}}, 3);
}

NNOPS_TEST(concat_nhwc_axis2_H_multi_c8) {
    // H-axis concat with multiple channel planes (C=10)
    test_concat_nhwc({{1, 10, 4, 4}, {1, 10, 6, 4}}, 2);
}

NNOPS_TEST(concat_nhwc_axis0_multi_c8) {
    // N-axis concat with multiple channel planes
    test_concat_nhwc({{2, 10, 4, 4}, {1, 10, 4, 4}}, 0);
}

// ============================================================
// 3D layout tests (NDHWC)
// ============================================================

NNOPS_TEST(concat_ndhwc_axis1_C) {
    // C-axis concat: [1, 3, 4, 4, 4] + [1, 5, 4, 4, 4] → [1, 8, 4, 4, 4]
    test_concat_nhwc({{1, 3, 4, 4, 4}, {1, 5, 4, 4, 4}}, 1);
}

NNOPS_TEST(concat_ndhwc_axis1_C_multi) {
    // C-axis concat with multiple channel planes (10ch + 8ch → 18ch)
    test_concat_nhwc({{1, 10, 2, 4, 4}, {1, 8, 2, 4, 4}}, 1);
}

NNOPS_TEST(concat_ndhwc_axis2_D) {
    // D-axis concat: [1, 3, 2, 4, 4] + [1, 3, 3, 4, 4] → [1, 3, 5, 4, 4]
    test_concat_nhwc({{1, 3, 2, 4, 4}, {1, 3, 3, 4, 4}}, 2);
}

NNOPS_TEST(concat_ndhwc_axis3_H) {
    // H-axis concat
    test_concat_nhwc({{1, 3, 2, 4, 4}, {1, 3, 2, 6, 4}}, 3);
}

NNOPS_TEST(concat_ndhwc_axis4_W) {
    // W-axis concat
    test_concat_nhwc({{1, 3, 2, 4, 6}, {1, 3, 2, 4, 4}}, 4);
}
#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_move_test_concat_cpp {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::mv;



// ============================================================
// Concat and Split
// ============================================================

NNOPS_TEST(cuda_concat_axis0) {
    for (DataType dt : {DataType::f32, DataType::f16}) {
        HostTensor a = mv_rnd({2, 3}, dt, true);
        HostTensor b = mv_rnd({3, 3}, dt);
        const HostTensor in[] = {std::move(a), std::move(b)};
        run_op_both(free_op(ConcatAttributes{0}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return concat_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return concat(a, o[0], i, c); }),
                 std::span<const HostTensor>(in), "cuda_concat_axis0");
    }
}


NNOPS_TEST(cuda_concat_axis2) {
    HostTensor a = mv_rnd({2, 3, 4});
    HostTensor b = mv_rnd({2, 3, 2});
    HostTensor c = mv_rnd({2, 3, 1});
    const HostTensor in[] = {std::move(a), std::move(b), std::move(c)};
    run_op_both(free_op(ConcatAttributes{2}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return concat_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return concat(a, o[0], i, c); }),
             std::span<const HostTensor>(in), "cuda_concat_axis2");
}


NNOPS_TEST(cuda_concat_negative_axis_and_rank1) {
    {
        HostTensor a = mv_rnd({2, 3}, DataType::f16);
        HostTensor b = mv_rnd({2, 4}, DataType::f16);
        const HostTensor in[] = {std::move(a), std::move(b)};
        run_op_both(free_op(ConcatAttributes{-1}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return concat_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return concat(a, o[0], i, c); }),
                 std::span<const HostTensor>(in), "cuda_concat_neg_axis");
    }
    {
        // Rank 1 is the plain-copy path: no axis to band.
        HostTensor a = mv_rnd({3}, DataType::f32);
        HostTensor b = mv_rnd({2}, DataType::f32);
        const HostTensor in[] = {std::move(a), std::move(b)};
        run_op_both(free_op(ConcatAttributes{0}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return concat_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return concat(a, o[0], i, c); }),
                 std::span<const HostTensor>(in), "cuda_concat_rank1");
    }
}


NNOPS_TEST(cuda_concat_int_dtypes) {
    for (DataType dt : {DataType::s8, DataType::u8, DataType::s32, DataType::s64}) {
        HostTensor a = mv_raw({2, 3}, dt);
        HostTensor b = mv_raw({3, 3}, dt);
        const HostTensor in[] = {std::move(a), std::move(b)};
        run_op_both(free_op(ConcatAttributes{0}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return concat_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return concat(a, o[0], i, c); }),
                 std::span<const HostTensor>(in), "cuda_concat_int");
    }
    {
        // Last-axis bands keep the copy a run; the rank-1 form is the flat copy.
        HostTensor a = mv_raw({2, 3, 4}, DataType::s64);
        HostTensor b = mv_raw({2, 3, 2}, DataType::s64);
        const HostTensor in[] = {std::move(a), std::move(b)};
        run_op_both(free_op(ConcatAttributes{-1}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return concat_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return concat(a, o[0], i, c); }),
                 std::span<const HostTensor>(in), "cuda_concat_int_last_axis");
    }
    {
        HostTensor a = mv_raw({3}, DataType::s64);
        HostTensor b = mv_raw({2}, DataType::s64);
        const HostTensor in[] = {std::move(a), std::move(b)};
        run_op_both(free_op(ConcatAttributes{0}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return concat_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return concat(a, o[0], i, c); }),
                 std::span<const HostTensor>(in), "cuda_concat_rank1_s64");
    }
}

}  // namespace cuda_merged_move_test_concat_cpp
#endif  // NNOPS_HAS_CUDA
