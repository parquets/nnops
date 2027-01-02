/// @file test_clamp.cpp
/// @brief Clamp operator tests (CPU and CUDA backends) — hand-checked bounds, a missing
///        min or max, add_to, f32/f16, and an NHWC input.
///
/// Clamp is elementwise, so a re-layout cannot change a value: the NHWC
/// case converts in, clamps, converts back and compares against a scalar clamp
/// of the logical input. The last case only checks that two independent calls
/// agree.

#include "nnops/ops/clamp.hpp"
#include "common/test_harness.hpp"
#include "common/random_tensor.hpp"
#include "common/test_helpers.hpp"
#include "common/channel_last.hpp"
#include "nnops/detail/simd/simd.hpp"

#include <vector>
#include <algorithm>
#include <limits>
#include <cstring>
#include "nnops/nnops.hpp"
#include "nnops/ops/cast.hpp"   // not in the umbrella header
#include "nnops/ops/cumsum.hpp" // ditto
#include "nnops/ops/reduce.hpp"
#include "nnops/ops/softmax.hpp"
#include "nnops/ops/topk.hpp"
#include "nnops/ops/pool1d.hpp" // not in the umbrella header
#include "common/cuda_test_helper.hpp"
#include <cmath>
#include <stdexcept>
#include <string>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_general_helpers.hpp"

using namespace nnops;

// ============================================================
// Hand-verified tests
// ============================================================

NNOPS_TEST(clamp_basic) {
    const int64_t shape[] = {3};
    float in_data[]  = {0.0f, 5.0f, 10.0f};
    float out_buf[3] = {};

    TensorView input(shape, DataType::f32, in_data);
    auto d = input.desc();

    ClampAttributes attrs;
    attrs.min_val = 2.0f;
    attrs.max_val = 8.0f;

    const TensorDesc in_arr[] = {d};
    TensorDesc desc0;
    clamp_output_desc(attrs, in_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, 1);
    NNOPS_EXPECT_EQ(desc0.dims[0], 3);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    TensorView output = test::make_channel_first(desc0, out_buf);
    const TensorView ins[] = {input};
    clamp(attrs, output, ins[0]);

    NNOPS_EXPECT_NEAR(out_buf[0], 2.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], 5.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 8.0f, 1e-5f);
}

NNOPS_TEST(clamp_no_min) {
    const int64_t shape[] = {4};
    float in_data[]  = {-100.0f, -1.0f, 5.0f, 100.0f};
    float out_buf[4] = {};

    TensorView input(shape, DataType::f32, in_data);

    ClampAttributes attrs;
    attrs.max_val = 10.0f;  // only upper bound

    const TensorDesc in_arr[] = {input.desc()};
    TensorDesc desc0;
    clamp_output_desc(attrs, in_arr, desc0);
    TensorView output = test::make_channel_first(desc0, out_buf);
    const TensorView ins[] = {input};
    clamp(attrs, output, ins[0]);

    NNOPS_EXPECT_NEAR(out_buf[0], -100.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], -1.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 5.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[3], 10.0f, 1e-5f);
}

NNOPS_TEST(clamp_no_max) {
    const int64_t shape[] = {4};
    float in_data[]  = {-100.0f, -1.0f, 5.0f, 100.0f};
    float out_buf[4] = {};

    TensorView input(shape, DataType::f32, in_data);

    ClampAttributes attrs;
    attrs.min_val = 0.0f;  // only lower bound

    const TensorDesc in_arr[] = {input.desc()};
    TensorDesc desc0;
    clamp_output_desc(attrs, in_arr, desc0);
    TensorView output = test::make_channel_first(desc0, out_buf);
    const TensorView ins[] = {input};
    clamp(attrs, output, ins[0]);

    NNOPS_EXPECT_NEAR(out_buf[0], 0.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], 0.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 5.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[3], 100.0f, 1e-5f);
}

// ============================================================
// Random data tests
// ============================================================

NNOPS_TEST(clamp_random_f32) {
    auto [in_vec, input] = test::make_random_tensor({1000}, -10.0f, 10.0f, 222);

    auto d = input.desc();
    ClampAttributes attrs;
    attrs.min_val = -2.0f;
    attrs.max_val = 3.0f;

    const TensorDesc in_arr[] = {d};
    TensorDesc desc0;
    clamp_output_desc(attrs, in_arr, desc0);
    NNOPS_EXPECT_EQ(desc0.dims[0], 1000);

    std::vector<float> out_buf(1000);
    TensorView output = test::make_channel_first(desc0, out_buf.data());
    const TensorView ins[] = {input};
    clamp(attrs, output, ins[0]);

    for (int i = 0; i < 1000; ++i) {
        float expected = std::max(-2.0f, std::min(3.0f, in_vec[i]));
        NNOPS_EXPECT_NEAR(out_buf[i], expected, 1e-5f);
    }
}

NNOPS_TEST(clamp_random_f16) {
    auto [in_vec, _] = test::make_random_tensor({500}, -5.0f, 5.0f, 333);

    std::vector<nnops::backend::cpu::half> in_half(500);
    for (int i = 0; i < 500; ++i) {
        simd::s_store(&in_half[i], in_vec[i]);
    }

    const int64_t shape[] = {500};
    TensorView input(shape, DataType::f16, in_half.data());
    auto d = input.desc();

    ClampAttributes attrs;
    attrs.min_val = -1.0f;
    attrs.max_val = 2.0f;

    const TensorDesc in_arr[] = {d};
    TensorDesc desc0;
    clamp_output_desc(attrs, in_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f16);
    std::vector<nnops::backend::cpu::half> out_buf(500);
    TensorView output = test::make_channel_first(desc0, out_buf.data());
    const TensorView ins[] = {input};
    clamp(attrs, output, ins[0]);

    for (int i = 0; i < 500; ++i) {
        float result = simd::s_load(&out_buf[i]);
        float expected = std::max(-1.0f, std::min(2.0f, in_vec[i]));
        NNOPS_EXPECT_NEAR(result, expected, 1e-3f);
    }
}

NNOPS_TEST(clamp_add_to) {
    const int64_t shape[] = {3};
    float in_data[]  = {0.0f, 5.0f, 10.0f};
    float out_buf[3] = {1.0f, 2.0f, 3.0f};  // pre-fill

    TensorView input(shape, DataType::f32, in_data);

    ClampAttributes attrs;
    attrs.min_val = 2.0f;
    attrs.max_val = 8.0f;
    attrs.add_to = true;

    const TensorDesc in_arr[] = {input.desc()};
    TensorDesc desc0;
    clamp_output_desc(attrs, in_arr, desc0);
    TensorView output = test::make_channel_first(desc0, out_buf);
    const TensorView ins[] = {input};
    clamp(attrs, output, ins[0]);

    // out = prefill + clamp(in): 1+2=3, 2+5=7, 3+8=11
    NNOPS_EXPECT_NEAR(out_buf[0], 3.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], 7.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 11.0f, 1e-5f);
}

// ============================================================
// NHWC input
// ============================================================

NNOPS_TEST(clamp_nhwc_layout) {
    const int64_t N = 1, C = 16, H = 4, W = 4;
    auto [in_vec, input_channel_first] = test::make_random_tensor({N, C, H, W}, -10.0f, 10.0f, 444);

    const int64_t S = H * W;
    std::vector<float> cl_in = test::to_channel_last(
        std::span<const float>(input_channel_first.ptr<float>(),
                               static_cast<size_t>(input_channel_first.numel())),
        N, C, S);
    TensorView input_cl(input_channel_first.shape_span(), DataType::f32, cl_in.data(),
                        TensorLayout::NHWC);

    std::vector<float> cl_out_buf(static_cast<size_t>(input_cl.numel()), 0.0f);
    TensorView output_cl(input_channel_first.shape_span(), DataType::f32, cl_out_buf.data(),
                         TensorLayout::NHWC);

    ClampAttributes attrs;
    attrs.min_val = -2.0f;
    attrs.max_val = 3.0f;

    const TensorView ins[] = {input_cl};
    clamp(attrs, output_cl, ins[0]);

    // Back to dense order so the comparison is against logical order.
    std::vector<float> out_channel_first = test::to_channel_first(
        std::span<const float>(output_cl.ptr<float>(), static_cast<size_t>(output_cl.numel())),
        N, C, S);

    for (size_t i = 0; i < in_vec.size(); ++i) {
        float expected = std::max(-2.0f, std::min(3.0f, in_vec[i]));
        NNOPS_EXPECT_NEAR(out_channel_first[i], expected, 1e-5f);
    }
}

NNOPS_TEST(clamp_repeat_agrees) {
    const int64_t shape[] = {4};
    float in_data[]  = {-5.0f, 0.0f, 5.0f, 10.0f};
    float out_buf_a[4] = {};
    float out_buf_b[4] = {};

    TensorView input(shape, DataType::f32, in_data);
    const TensorDesc in_arr[] = {input.desc()};

    ClampAttributes attrs;
    attrs.min_val = 0.0f;
    attrs.max_val = 7.0f;

    {
        TensorDesc desc0;
        clamp_output_desc(attrs, in_arr, desc0);
        TensorView output = test::make_channel_first(desc0, out_buf_a);
        clamp(attrs, output, input);
    }

    {
        TensorDesc desc0;
        clamp_output_desc(attrs, in_arr, desc0);
        TensorView output = test::make_channel_first(desc0, out_buf_b);
        clamp(attrs, output, input);
    }

    for (int i = 0; i < 4; ++i) {
        NNOPS_EXPECT_NEAR(out_buf_a[i], out_buf_b[i], 1e-5f);
    }
}
#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_general_test_clamp_cpp {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::cg;



// =========================================================================
//  Clamp
// =========================================================================

NNOPS_TEST(cuda_clamp_and_residual) {
    const std::vector<int64_t> shape = {4, 7};
    HostTensor x = make_host_random(shape, DataType::f32, false, 31, -2.0f, 2.0f);
    ClampAttributes a;
    a.min_val = -0.5f;
    a.max_val = 0.75f;
    cg_check(free_op(a, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return clamp_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return clamp(a, o[0], i[0], c); }), {&x}, 0.0, "clamp f32");

    // add_to reads the destination; the test starts both sides from zero, so
    // the cg_check is the clamped sum against the CPU's same order.
    a.add_to = true;
    cg_check(free_op(a, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return clamp_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return clamp(a, o[0], i[0], c); }), {&x}, 1e-7, "clamp f32 add_to");

    HostTensor h = make_host_random(shape, DataType::f16, false, 37, -2.0f, 2.0f);
    cg_check(free_op(a, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return clamp_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return clamp(a, o[0], i[0], c); }), {&h}, 0.0, "clamp f16 add_to");
}

}  // namespace cuda_merged_general_test_clamp_cpp
#endif  // NNOPS_HAS_CUDA


#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_general_test_clamp_nan {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::cg;

NNOPS_TEST(cuda_clamp_nan_matches_cpu) {
    HostTensor x = make_host_random(std::vector<int64_t>{4, 17}, DataType::f32, false, 71,
                                    -2.0f, 2.0f);
    auto* p = reinterpret_cast<float*>(x.bytes.data());
    p[0] = std::nanf("");
    p[23] = -std::nanf("");
    ClampAttributes a;
    a.min_val = -0.5f;
    a.max_val = 0.75f;
    cg_check(free_op(a, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return clamp_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return clamp(a, o[0], i[0], c); }),
             {&x}, 0.0, "clamp NaN f32");
}

}  // namespace cuda_merged_general_test_clamp_nan
#endif
