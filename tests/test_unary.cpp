/// @file test_unary.cpp
/// @brief Unary operator unit tests, CPU and CUDA backends.
///
/// Desk-checked scalar cases for Exp/Log/Sin/Cos/Tanh/Abs/Neg/Sqrt on small
/// rank-1 tensors, compared against std:: or literal values (Sin/Cos feed 0,
/// pi/2 and pi). The f32 cases first check unary_output_desc preserves rank,
/// dims, dense layout and dtype; the f16 cases check the output dtype. `add_to`
/// is the accumulating form: the output buffer arrives pre-filled and the op
/// adds into it instead of overwriting. Random data sweeps for Abs and Exp and
/// a rank-2 Sqrt case round out the float side.
///
/// The f16 cases run Exp and Abs through the half-precision path with the f32
/// reference kept on the original input — the one place the two sides differ —
/// so their tolerance widens to 1e-2.
///
/// The quantized cases are the fused dequant → op → requant path: both input and
/// output views already carry QuantParams over pre-quantized data. PerTensor and
/// PerToken (here one scale per row of a rank-2 tensor) both appear, the u8 case
/// is asymmetric with zero_point 128, and Exp shows a transcendental op carried
/// through the same path.

#include "nnops/ops/unary.hpp"
#include "common/test_harness.hpp"
#include "common/random_tensor.hpp"
#include "common/compare.hpp"
#include "common/test_helpers.hpp"

#include <vector>
#include <cmath>
#include "nnops/ops/activation.hpp"
#include "nnops/ops/softmax.hpp"
#include "nnops/ops/eltwise.hpp"
#include "common/cuda_test_helper.hpp"
#include "common/cuda_test_helper.hpp"
#include "common/cuda_elementwise_helpers.hpp"

using namespace nnops;

namespace {
TensorDesc unary_desc(const UnaryAttributes& attrs, const TensorDesc& d)
{
    TensorDesc out;
    (void)unary_output_desc(attrs, std::span<const TensorDesc>(&d, 1), out);
    return out;
}
} // namespace

NNOPS_TEST(unary_exp) {
    const int64_t shape[] = {3};
    float in_data[]  = {0.0f, 1.0f, 2.0f};
    float out_buf[3] = {};

    TensorView input(shape, DataType::f32, in_data);
    auto d = input.desc();

    UnaryAttributes attrs;
    attrs.type = UnaryType::Exp;
    const TensorDesc in_arr[] = {d};
    const TensorDesc desc0 = unary_desc(attrs, d);

    NNOPS_EXPECT_EQ(desc0.rank, 1);
    NNOPS_EXPECT_EQ(desc0.dims[0], 3);
    NNOPS_EXPECT_EQ(desc0.layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    TensorView output = test::make_channel_first(desc0, out_buf);
    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    NNOPS_EXPECT_NEAR(out_buf[0], std::exp(0.0f), 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], std::exp(1.0f), 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], std::exp(2.0f), 1e-5f);
}

NNOPS_TEST(unary_log) {
    const int64_t shape[] = {3};
    float in_data[]  = {1.0f, 2.0f, 10.0f};
    float out_buf[3] = {};

    TensorView input(shape, DataType::f32, in_data);
    auto d = input.desc();

    UnaryAttributes attrs;
    attrs.type = UnaryType::Log;
    const TensorDesc in_arr[] = {d};
    const TensorDesc desc0 = unary_desc(attrs, d);

    NNOPS_EXPECT_EQ(desc0.rank, 1);
    NNOPS_EXPECT_EQ(desc0.dims[0], 3);
    NNOPS_EXPECT_EQ(desc0.layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    TensorView output = test::make_channel_first(desc0, out_buf);
    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    NNOPS_EXPECT_NEAR(out_buf[0], std::log(1.0f), 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], std::log(2.0f), 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], std::log(10.0f), 1e-5f);
}

NNOPS_TEST(unary_sin) {
    const int64_t shape[] = {3};
    float in_data[]  = {0.0f, 1.5707963f, 3.1415927f};
    float out_buf[3] = {};

    TensorView input(shape, DataType::f32, in_data);
    auto d = input.desc();

    UnaryAttributes attrs;
    attrs.type = UnaryType::Sin;
    const TensorDesc in_arr[] = {d};
    const TensorDesc desc0 = unary_desc(attrs, d);

    NNOPS_EXPECT_EQ(desc0.rank, 1);
    NNOPS_EXPECT_EQ(desc0.dims[0], 3);
    NNOPS_EXPECT_EQ(desc0.layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    TensorView output = test::make_channel_first(desc0, out_buf);
    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    NNOPS_EXPECT_NEAR(out_buf[0], 0.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], 1.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 0.0f, 1e-5f);
}

NNOPS_TEST(unary_cos) {
    const int64_t shape[] = {3};
    float in_data[]  = {0.0f, 1.5707963f, 3.1415927f};
    float out_buf[3] = {};

    TensorView input(shape, DataType::f32, in_data);
    auto d = input.desc();

    UnaryAttributes attrs;
    attrs.type = UnaryType::Cos;
    const TensorDesc in_arr[] = {d};
    const TensorDesc desc0 = unary_desc(attrs, d);

    NNOPS_EXPECT_EQ(desc0.rank, 1);
    NNOPS_EXPECT_EQ(desc0.dims[0], 3);
    NNOPS_EXPECT_EQ(desc0.layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    TensorView output = test::make_channel_first(desc0, out_buf);
    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    NNOPS_EXPECT_NEAR(out_buf[0], 1.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], 0.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], -1.0f, 1e-4f);
}

NNOPS_TEST(unary_tanh) {
    const int64_t shape[] = {3};
    float in_data[]  = {0.0f, 1.0f, -1.0f};
    float out_buf[3] = {};

    TensorView input(shape, DataType::f32, in_data);
    auto d = input.desc();

    UnaryAttributes attrs;
    attrs.type = UnaryType::Tanh;
    const TensorDesc in_arr[] = {d};
    const TensorDesc desc0 = unary_desc(attrs, d);

    NNOPS_EXPECT_EQ(desc0.rank, 1);
    NNOPS_EXPECT_EQ(desc0.dims[0], 3);
    NNOPS_EXPECT_EQ(desc0.layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    TensorView output = test::make_channel_first(desc0, out_buf);
    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    NNOPS_EXPECT_NEAR(out_buf[0], std::tanh(0.0f), 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], std::tanh(1.0f), 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], std::tanh(-1.0f), 1e-5f);
}

NNOPS_TEST(unary_abs) {
    const int64_t shape[] = {4};
    float in_data[]  = {-3.0f, 0.0f, 5.0f, -2.5f};
    float out_buf[4] = {};

    TensorView input(shape, DataType::f32, in_data);
    auto d = input.desc();

    UnaryAttributes attrs;
    attrs.type = UnaryType::Abs;
    const TensorDesc in_arr[] = {d};
    const TensorDesc desc0 = unary_desc(attrs, d);

    NNOPS_EXPECT_EQ(desc0.rank, 1);
    NNOPS_EXPECT_EQ(desc0.dims[0], 4);
    NNOPS_EXPECT_EQ(desc0.layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    TensorView output = test::make_channel_first(desc0, out_buf);
    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    NNOPS_EXPECT_NEAR(out_buf[0], 3.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[1], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[2], 5.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[3], 2.5f, 1e-6f);
}

NNOPS_TEST(unary_neg) {
    const int64_t shape[] = {3};
    float in_data[]  = {1.0f, -2.0f, 0.0f};
    float out_buf[3] = {};

    TensorView input(shape, DataType::f32, in_data);
    auto d = input.desc();

    UnaryAttributes attrs;
    attrs.type = UnaryType::Neg;
    const TensorDesc in_arr[] = {d};
    const TensorDesc desc0 = unary_desc(attrs, d);

    NNOPS_EXPECT_EQ(desc0.rank, 1);
    NNOPS_EXPECT_EQ(desc0.dims[0], 3);
    NNOPS_EXPECT_EQ(desc0.layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    TensorView output = test::make_channel_first(desc0, out_buf);
    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    NNOPS_EXPECT_NEAR(out_buf[0], -1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[1], 2.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[2], 0.0f, 1e-6f);
}

NNOPS_TEST(unary_sqrt) {
    const int64_t shape[] = {3};
    float in_data[]  = {0.0f, 4.0f, 9.0f};
    float out_buf[3] = {};

    TensorView input(shape, DataType::f32, in_data);
    auto d = input.desc();

    UnaryAttributes attrs;
    attrs.type = UnaryType::Sqrt;
    const TensorDesc in_arr[] = {d};
    const TensorDesc desc0 = unary_desc(attrs, d);

    NNOPS_EXPECT_EQ(desc0.rank, 1);
    NNOPS_EXPECT_EQ(desc0.dims[0], 3);
    NNOPS_EXPECT_EQ(desc0.layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    TensorView output = test::make_channel_first(desc0, out_buf);
    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    NNOPS_EXPECT_NEAR(out_buf[0], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[1], 2.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_buf[2], 3.0f, 1e-6f);
}

NNOPS_TEST(unary_add_to) {
    const int64_t shape[] = {3};
    float in_data[]  = {1.0f, 2.0f, 3.0f};
    float out_buf[] = {10.0f, 20.0f, 30.0f};  // initial

    TensorView input(shape, DataType::f32, in_data);
    auto d = input.desc();

    UnaryAttributes attrs;
    attrs.type = UnaryType::Exp;
    attrs.add_to = true;
    const TensorDesc in_arr[] = {d};
    const TensorDesc desc0 = unary_desc(attrs, d);

    NNOPS_EXPECT_EQ(desc0.rank, 1);
    NNOPS_EXPECT_EQ(desc0.dims[0], 3);
    NNOPS_EXPECT_EQ(desc0.layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    TensorView output = test::make_channel_first(desc0, out_buf);
    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    NNOPS_EXPECT_NEAR(out_buf[0], 10.0f + std::exp(1.0f), 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], 20.0f + std::exp(2.0f), 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 30.0f + std::exp(3.0f), 1e-5f);
}

NNOPS_TEST(unary_random_abs) {
    auto [in_vec, input] = test::make_random_tensor({1000}, -10.0f, 10.0f, 111);
    auto d = input.desc();

    UnaryAttributes attrs;
    attrs.type = UnaryType::Abs;
    const TensorDesc in_arr[] = {d};
    const TensorDesc desc0 = unary_desc(attrs, d);

    NNOPS_EXPECT_EQ(desc0.rank, 1);
    NNOPS_EXPECT_EQ(desc0.dims[0], 1000);
    NNOPS_EXPECT_EQ(desc0.layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    std::vector<float> out_buf(1000);
    TensorView output = test::make_channel_first(desc0, out_buf.data());
    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    for (int i = 0; i < 1000; ++i) {
        NNOPS_EXPECT_TRUE(out_buf[i] >= 0.0f);
        NNOPS_EXPECT_NEAR(out_buf[i], std::abs(in_vec[i]), 1e-5f);
    }
}

NNOPS_TEST(unary_random_exp) {
    auto [in_vec, input] = test::make_random_tensor({500}, -2.0f, 2.0f, 222);
    auto d = input.desc();

    UnaryAttributes attrs;
    attrs.type = UnaryType::Exp;
    const TensorDesc in_arr[] = {d};
    const TensorDesc desc0 = unary_desc(attrs, d);

    NNOPS_EXPECT_EQ(desc0.rank, 1);
    NNOPS_EXPECT_EQ(desc0.dims[0], 500);
    NNOPS_EXPECT_EQ(desc0.layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    std::vector<float> out_buf(500);
    TensorView output = test::make_channel_first(desc0, out_buf.data());
    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    for (int i = 0; i < 500; ++i) {
        NNOPS_EXPECT_NEAR(out_buf[i], std::exp(in_vec[i]), 1e-4f);
    }
}

NNOPS_TEST(unary_2d_sqrt) {
    const int64_t shape[] = {2, 3};
    float in_data[]  = {1.0f, 4.0f, 9.0f, 16.0f, 25.0f, 36.0f};
    float out_buf[6] = {};

    TensorView input(shape, DataType::f32, in_data);
    auto d = input.desc();

    UnaryAttributes attrs;
    attrs.type = UnaryType::Sqrt;
    const TensorDesc in_arr[] = {d};
    const TensorDesc desc0 = unary_desc(attrs, d);

    NNOPS_EXPECT_EQ(desc0.rank, 2);
    NNOPS_EXPECT_EQ(desc0.dims[0], 2);
    NNOPS_EXPECT_EQ(desc0.dims[1], 3);
    NNOPS_EXPECT_EQ(desc0.layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    TensorView output = test::make_channel_first(desc0, out_buf);
    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    for (int i = 0; i < 6; ++i) {
        NNOPS_EXPECT_NEAR(out_buf[i], std::sqrt(in_data[i]), 1e-5f);
    }
}

NNOPS_TEST(unary_random_exp_f16) {
    auto [f32_vec, _] = test::make_random_tensor({400}, -2.0f, 2.0f, 900);

    auto f16_vec = test::f32_to_f16(f32_vec);

    const int64_t shape[] = {400};
    TensorView input(shape, DataType::f16, f16_vec.data());

    UnaryAttributes attrs;
    attrs.type = UnaryType::Exp;

    auto d = input.desc();
    const TensorDesc in_arr[] = {d};
    const TensorDesc desc0 = unary_desc(attrs, d);

    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f16);

    std::vector<nnops::backend::cpu::half> out_buf(400);
    TensorView output = test::make_channel_first(desc0, out_buf.data());
    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    for (int i = 0; i < 400; ++i) {
        float result = simd::s_load(&out_buf[i]);
        NNOPS_EXPECT_TRUE(std::isfinite(result));
        NNOPS_EXPECT_NEAR(result, std::exp(f32_vec[i]), 1e-2f);
    }
}

NNOPS_TEST(unary_random_abs_f16) {
    auto [f32_vec, _] = test::make_random_tensor({400}, -10.0f, 10.0f, 901);

    auto f16_vec = test::f32_to_f16(f32_vec);

    const int64_t shape[] = {400};
    TensorView input(shape, DataType::f16, f16_vec.data());

    UnaryAttributes attrs;
    attrs.type = UnaryType::Abs;

    auto d = input.desc();
    const TensorDesc in_arr[] = {d};
    const TensorDesc desc0 = unary_desc(attrs, d);

    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f16);

    std::vector<nnops::backend::cpu::half> out_buf(400);
    TensorView output = test::make_channel_first(desc0, out_buf.data());
    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    for (int i = 0; i < 400; ++i) {
        float result = simd::s_load(&out_buf[i]);
        NNOPS_EXPECT_TRUE(result >= 0.0f);
        NNOPS_EXPECT_NEAR(result, std::abs(f32_vec[i]), 1e-2f);
    }
}

NNOPS_TEST(unary_quant_per_tensor_s8_to_s8) {
    // Fused s8 → s8, per-tensor scale 0.1, zero_point 0.
    const int64_t shape[] = {4};
    int8_t in_data[] = {-10, -5, 0, 5};

    QuantParams in_qp;
    in_qp.scale = 0.1f;
    in_qp.granularity = QuantGranularity::PerTensor;
    TensorView input(shape, DataType::s8, in_data, TensorLayout::Dense, in_qp);

    UnaryAttributes attrs;
    attrs.type = UnaryType::Abs;

    int8_t out_buf[4] = {};
    QuantParams out_qp;
    out_qp.scale = 0.1f;
    out_qp.granularity = QuantGranularity::PerTensor;
    TensorView output(shape, DataType::s8, out_buf, TensorLayout::Dense, out_qp);

    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    // dequant: [-1, -0.5, 0, 0.5] → abs → [1, 0.5, 0, 0.5] → /0.1 → [10, 5, 0, 5]
    NNOPS_EXPECT_EQ(out_buf[0], 10);
    NNOPS_EXPECT_EQ(out_buf[1], 5);
    NNOPS_EXPECT_EQ(out_buf[2], 0);
    NNOPS_EXPECT_EQ(out_buf[3], 5);
}

NNOPS_TEST(unary_quant_per_token_s8_to_s8) {
    // Per-token: one scale per row; the output reuses the input's scales.
    const int64_t shape[] = {2, 4};
    int8_t in_data[] = {1, -2, 3, -4,  10, -20, 30, -40};

    float scale_data[] = {0.25f, 0.1f};
    QuantParams in_qp;
    in_qp.granularity = QuantGranularity::PerToken;
    in_qp.scale_data = scale_data;
    in_qp.num_scales = 2;
    TensorView input(shape, DataType::s8, in_data, TensorLayout::Dense, in_qp);

    UnaryAttributes attrs;
    attrs.type = UnaryType::Neg;

    int8_t out_buf[8] = {};
    QuantParams out_qp;
    out_qp.granularity = QuantGranularity::PerToken;
    out_qp.scale_data = scale_data;   // reuse same scales
    out_qp.num_scales = 2;
    TensorView output(shape, DataType::s8, out_buf, TensorLayout::Dense, out_qp);

    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    // Row0: neg([0.25,-0.5,0.75,-1])/0.25 = [-1,2,-3,4]
    // Row1: neg([1,-2,3,-4])/0.1 = [-10,20,-30,40]
    const int8_t expected[] = {-1, 2, -3, 4, -10, 20, -30, 40};
    for (int i = 0; i < 8; ++i) {
        NNOPS_EXPECT_EQ(out_buf[i], expected[i]);
    }
}

NNOPS_TEST(unary_quant_per_tensor_u8_to_u8) {
    // Asymmetric u8 → u8 (fused), Abs. scale=0.5, zp=128.
    const int64_t shape[] = {3};
    uint8_t in_data[] = {128, 0, 255};

    QuantParams in_qp;
    in_qp.scale = 0.5f;
    in_qp.zero_point = 128;
    in_qp.granularity = QuantGranularity::PerTensor;
    TensorView input(shape, DataType::u8, in_data, TensorLayout::Dense, in_qp);

    UnaryAttributes attrs;
    attrs.type = UnaryType::Abs;

    uint8_t out_buf[3] = {};
    QuantParams out_qp;
    out_qp.scale = 0.5f;
    out_qp.zero_point = 128;
    out_qp.granularity = QuantGranularity::PerTensor;
    TensorView output(shape, DataType::u8, out_buf, TensorLayout::Dense, out_qp);

    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    // dequant: (128-128)*0.5=0, (0-128)*0.5=-64, (255-128)*0.5=63.5
    // abs: [0, 64, 63.5] → /0.5 + 128 → [128, 256, 255] → clamp → [128, 255, 255]
    NNOPS_EXPECT_EQ(out_buf[0], 128);
    NNOPS_EXPECT_EQ(out_buf[1], 255);
    NNOPS_EXPECT_EQ(out_buf[2], 255);
}

NNOPS_TEST(unary_quant_per_tensor_s8_exp) {
    // Exp through the fused path at scale 1 / zero_point 0.
    const int64_t shape[] = {3};
    int8_t in_data[] = {0, 1, 2};

    QuantParams qp;
    qp.scale = 1.0f;
    qp.granularity = QuantGranularity::PerTensor;
    TensorView input(shape, DataType::s8, in_data, TensorLayout::Dense, qp);

    UnaryAttributes attrs;
    attrs.type = UnaryType::Exp;

    int8_t out_buf[3] = {};
    TensorView output(shape, DataType::s8, out_buf, TensorLayout::Dense, qp);

    const TensorView ins[] = {input};
    unary(attrs, output, ins[0]);

    // exp([0,1,2]) ≈ [1, 2.718, 7.389] → round → [1, 3, 7]
    NNOPS_EXPECT_EQ(out_buf[0], 1);
    NNOPS_EXPECT_EQ(out_buf[1], 3);
    NNOPS_EXPECT_EQ(out_buf[2], 7);
}


// ============================================================
// Graph-support set — exp2/log2/log10, the inverse trig and hyperbolic
// functions, and erfc. Each case pins the vector body and the scalar tail.
// ============================================================

template <class F>
static void check_unary_f32(UnaryType type, const std::vector<float>& xs,
                            F&& ref, float tol = 1e-5f)
{
    std::vector<float> in_data = xs;
    const int64_t shape[] = {static_cast<int64_t>(xs.size())};
    TensorView input(shape, DataType::f32, in_data.data());

    UnaryAttributes attrs;
    attrs.type = type;
    const TensorDesc in_arr[] = {input.desc()};
    const TensorDesc desc0 = unary_desc(attrs, in_arr[0]);
    NNOPS_EXPECT_EQ(desc0.numel(), static_cast<int64_t>(xs.size()));

    std::vector<float> out_buf(xs.size());
    auto output = test::make_channel_first(desc0, out_buf.data());

    const TensorView ins[] = {input};
    NNOPS_EXPECT_TRUE(is_ok(unary(attrs, output, ins[0])));

    for (size_t i = 0; i < xs.size(); ++i) {
        NNOPS_EXPECT_NEAR(out_buf[i], ref(xs[i]), tol);
    }
}

NNOPS_TEST(unary_exp2) {
    check_unary_f32(UnaryType::Exp2, {-2.0f, -0.5f, 0.0f, 1.0f, 3.5f, 10.0f},
                    [](float x) { return std::exp2(x); });
}

NNOPS_TEST(unary_log2) {
    check_unary_f32(UnaryType::Log2, {0.25f, 0.5f, 1.0f, 2.0f, 8.0f, 1024.0f},
                    [](float x) { return std::log2(x); });
}

NNOPS_TEST(unary_log10) {
    check_unary_f32(UnaryType::Log10, {0.001f, 0.1f, 1.0f, 10.0f, 1000.0f},
                    [](float x) { return std::log10(x); });
}

NNOPS_TEST(unary_asin_acos_atan) {
    check_unary_f32(UnaryType::Asin, {-0.9f, -0.3f, 0.0f, 0.5f, 1.0f},
                    [](float x) { return std::asin(x); });
    check_unary_f32(UnaryType::Acos, {-0.9f, -0.3f, 0.0f, 0.5f, 1.0f},
                    [](float x) { return std::acos(x); });
    check_unary_f32(UnaryType::Atan, {-3.0f, -1.0f, 0.0f, 1.0f, 3.0f},
                    [](float x) { return std::atan(x); });
}

NNOPS_TEST(unary_sinh_cosh) {
    check_unary_f32(UnaryType::Sinh, {-2.0f, -0.5f, 0.0f, 0.5f, 2.0f},
                    [](float x) { return std::sinh(x); });
    check_unary_f32(UnaryType::Cosh, {-2.0f, -0.5f, 0.0f, 0.5f, 2.0f},
                    [](float x) { return std::cosh(x); });
}

NNOPS_TEST(unary_asinh_acosh_atanh) {
    check_unary_f32(UnaryType::Asinh, {-3.0f, -1.0f, 0.0f, 1.0f, 3.0f},
                    [](float x) { return std::asinh(x); });
    check_unary_f32(UnaryType::Acosh, {1.0f, 1.5f, 2.0f, 10.0f},
                    [](float x) { return std::acosh(x); });
    check_unary_f32(UnaryType::Atanh, {-0.9f, -0.5f, 0.0f, 0.5f, 0.9f},
                    [](float x) { return std::atanh(x); });
}

NNOPS_TEST(unary_erfc) {
    check_unary_f32(UnaryType::Erfc, {-2.0f, -0.5f, 0.0f, 0.5f, 2.0f},
                    [](float x) { return std::erfc(x); });
}

NNOPS_TEST(unary_square_rsqrt) {
    check_unary_f32(UnaryType::Square, {-3.0f, -0.5f, 0.0f, 0.25f, 2.0f, 7.5f},
                    [](float x) { return x * x; });
    check_unary_f32(UnaryType::Rsqrt, {0.25f, 1.0f, 2.0f, 4.0f, 9.0f, 100.0f},
                    [](float x) { return 1.0f / std::sqrt(x); });
}

NNOPS_TEST(unary_trunc_expm1_log1p) {
    check_unary_f32(UnaryType::Trunc, {-2.7f, -2.0f, -0.5f, 0.0f, 0.5f, 2.0f, 2.7f},
                    [](float x) { return std::trunc(x); });
    check_unary_f32(UnaryType::Expm1, {-1.0f, -0.1f, 0.0f, 1e-4f, 1e-2f, 1.0f, 2.0f},
                    [](float x) { return std::expm1(x); }, 1e-5f);
    check_unary_f32(UnaryType::Log1p, {-0.9f, -0.5f, -1e-4f, 0.0f, 1e-4f, 0.5f, 2.0f},
                    [](float x) { return std::log1p(x); }, 1e-6f);
}

NNOPS_TEST(unary_erf_denormal_band) {
    // erf feeds the exact-GELU epilogue. Around |x| = 13.2-14.4 the erfc
    // approximation's exp() argument (p - u²) falls in the f32 denormal range;
    // the exponent floor at -80 in v_erf exists so those lanes stay fast, and
    // the value must still be ±1 to the last f32 bit.
    check_unary_f32(UnaryType::Erf,
                    {12.0f, 13.0f, 13.2f, 13.5f, 14.0f, 14.4f, 14.5f, 15.0f, 20.0f,
                     -13.5f, -14.0f},
                    [](float x) { return std::erf(x); }, 1e-7f);
}

NNOPS_TEST(unary_new_types_random_sweep) {
    // A width that is not a multiple of the lane count, so the scalar tail runs
    // after the vector body.
    std::vector<float> pos(257);
    for (size_t i = 0; i < pos.size(); ++i) {
        pos[i] = 0.05f + 3.0f * static_cast<float>(i) / 256.0f;
    }
    check_unary_f32(UnaryType::Log2,  pos, [](float x) { return std::log2(x); }, 1e-4f);
    check_unary_f32(UnaryType::Log10, pos, [](float x) { return std::log10(x); }, 1e-4f);
    check_unary_f32(UnaryType::Exp2,  pos, [](float x) { return std::exp2(x); }, 1e-4f);

    std::vector<float> unit(257);
    for (size_t i = 0; i < unit.size(); ++i) {
        unit[i] = -0.99f + 1.98f * static_cast<float>(i) / 256.0f;
    }
    check_unary_f32(UnaryType::Atanh, unit, [](float x) { return std::atanh(x); }, 1e-4f);
    check_unary_f32(UnaryType::Erfc,  unit, [](float x) { return std::erfc(x); }, 1e-4f);

    std::vector<float> wide(257);
    for (size_t i = 0; i < wide.size(); ++i) {
        wide[i] = -4.0f + 8.0f * static_cast<float>(i) / 256.0f;
    }
    // Exact up to f32 rounding of the libm call; Trunc/Expm1/Log1p run scalar,
    // Square/Rsqrt vectorize.
    check_unary_f32(UnaryType::Square, wide, [](float x) { return x * x; }, 1e-4f);
    check_unary_f32(UnaryType::Trunc, wide, [](float x) { return std::trunc(x); }, 0.0f);
    check_unary_f32(UnaryType::Expm1, wide, [](float x) { return std::expm1(x); }, 1e-4f);
    std::vector<float> tiny(257);
    for (size_t i = 0; i < tiny.size(); ++i) {
        tiny[i] = -0.99f + 1.98f * static_cast<float>(i) / 256.0f;
    }
    check_unary_f32(UnaryType::Log1p, tiny, [](float x) { return std::log1p(x); }, 1e-5f);
    std::vector<float> pos_rsqrt(257);
    for (size_t i = 0; i < pos_rsqrt.size(); ++i) {
        pos_rsqrt[i] = 0.01f + 5.0f * static_cast<float>(i) / 256.0f;
    }
    check_unary_f32(UnaryType::Rsqrt, pos_rsqrt, [](float x) { return 1.0f / std::sqrt(x); }, 1e-5f);
}
#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_elem_test_unary_cpp {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::ce;



NNOPS_TEST(cuda_unary_quant) {
    HostTensor x = make_host_int(std::vector<int64_t>{4, 48}, DataType::s8, 331, -128, 127);
    const QuantParams xq = per_tensor(0.02f, 3);
    const QuantParams yq = per_tensor(0.01f, -5);
    const TensorView xv = with_quant_params(x.view, xq);
    const TensorView ins[] = {xv};
    const HostTensor* owners[] = {&x};

    for (UnaryType t : {UnaryType::Exp, UnaryType::Tanh, UnaryType::Abs, UnaryType::Sign}) {
        UnaryAttributes attrs;
        attrs.type = t;
        run_quant_op(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return unary_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return unary(a, o[0], i[0], c); }),
                     std::span<const TensorView>(ins, 1),
                     std::span<const HostTensor* const>(owners, 1), yq, 1.0f,
                     "unary quant per-tensor");
    }
}


NNOPS_TEST(cuda_unary_quant_per_token_u8) {
    const int64_t rows = 3, cols = 32;
    HostTensor x = make_host_int(std::vector<int64_t>{rows, cols}, DataType::u8, 337, 0, 255);
    std::vector<float> xs, ys;
    std::vector<int32_t> xz, yz;
    QuantParams xq, yq;
    fill_per_token(rows, 339, xs, xz, xq);
    fill_per_token(rows, 341, ys, yz, yq);
    // A u8 zero point instead of the signed spread.
    for (int64_t r = 0; r < rows; ++r) {
        xz[static_cast<size_t>(r)] = 100 + static_cast<int32_t>(r);
        yz[static_cast<size_t>(r)] = 120 - static_cast<int32_t>(r);
    }
    const TensorView xv = with_quant_params(x.view, xq);
    const TensorView ins[] = {xv};
    const HostTensor* owners[] = {&x};
    UnaryAttributes attrs;
    attrs.type = UnaryType::Sin;
    run_quant_op(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return unary_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return unary(a, o[0], i[0], c); }),
                 std::span<const TensorView>(ins, 1),
                 std::span<const HostTensor* const>(owners, 1), yq, 1.0f,
                 "unary quant per-token u8");
}

}  // namespace cuda_merged_elem_test_unary_cpp
#endif  // NNOPS_HAS_CUDA

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_elem_test_unary_graph {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::ce;

NNOPS_TEST(cuda_unary_square_rsqrt_trunc_expm1_log1p) {
    const UnaryType types[] = {UnaryType::Square, UnaryType::Rsqrt, UnaryType::Trunc,
                               UnaryType::Expm1, UnaryType::Log1p};
    for (UnaryType t : types) {
        const bool positive = t == UnaryType::Rsqrt || t == UnaryType::Log1p;
        HostTensor x = make_host_random(std::vector<int64_t>{7, 37}, DataType::f32, true, 411,
                                        positive ? 0.05f : -2.0f, positive ? 3.0f : 2.0f,
                                        TensorLayout::Dense);
        UnaryAttributes attrs;
        attrs.type = t;
        const HostTensor ins[] = {x};
        run_op_close(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return unary_output_desc(at, d, o); },
                        [](auto& a, auto o, auto i, auto& c) { return unary(a, o[0], i[0], c); }),
                     ins, 1e-4f, 1e-4f, "cuda unary graph type f32");
        attrs.add_to = true;
        run_op_close(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return unary_output_desc(at, d, o); },
                        [](auto& a, auto o, auto i, auto& c) { return unary(a, o[0], i[0], c); }),
                     ins, 1e-4f, 1e-4f, "cuda unary graph type f32 add_to");
    }
    // Trunc has no quantized meaning and must be refused like Round/Ceil/Floor.
    HostTensor q = make_host_int(std::vector<int64_t>{8}, DataType::s8, 413, -128, 127);
    const QuantParams qp = per_tensor(0.02f, 0);
    const TensorView qv = with_quant_params(q.view, qp);
    std::vector<int8_t> obuf(8);
    TensorView ov = with_quant_params(TensorView(std::vector<int64_t>{8}, DataType::s8,
                                                 obuf.data()),
                                      qp);
    UnaryAttributes ta;
    ta.type = UnaryType::Trunc;
    NNOPS_EXPECT_TRUE(unary(ta, ov, qv, cuda_context()) == Status::unsupported);
}

}  // namespace cuda_merged_elem_test_unary_graph
#endif
